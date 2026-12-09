from __future__ import annotations

import copy
import csv
import json
import os
import platform
import random
import time
import traceback
import hashlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .aggregators import AggregatorState, aggregate, update_consistency
from .attacks import PartiallyPoisonedDataset, supports_gather
from .config import (ANTIFLIPPER_METHODS, CC_V2, CONSISTENCY_METHODS, CR_METHODS, HARD_EXCLUSION_METHODS,
                     REPORT_METHODS, REPORT_REPLACEMENT_METHODS, ExperimentConfig, LABEL_MAP, label_map, num_classes)

# Methods that make an explicit per-round keep/drop decision (zero weight = flagged).
# FedAvg, Median and Trimmed Mean never classify clients, so they get no detection metrics.
DETECTING_METHODS = ANTIFLIPPER_METHODS | {"multi_krum", "flame", "lfighter", "tolpegin", "fltrust", "foolsgold"}
from .data import FederatedData, build_federated_data
from .models import create_model


@dataclass
class ClientResult:
    client_id: int
    state: dict[str, torch.Tensor]
    local_loss: float
    reported_accuracy: float
    attacked: bool
    poisoned_examples: int
    eval_seconds: float = 0.0
    train_seconds: float = 0.0
    eval_samples: int = 0
    # Per-class correct predictions and sample counts of the report (labels as the
    # client sees them). Used by the class-conditional residual (antiflipper_cr*).
    class_correct: np.ndarray | None = None
    class_count: np.ndarray | None = None


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _identity(batch):
    return batch


def _augment_batch(data: torch.Tensor, generator: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Random crop (from a zero-padded image) and horizontal flip for an NCHW batch, on its device."""
    n, _, h, w = data.shape
    padded = F.pad(data, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (n,), device=data.device, generator=generator)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=data.device, generator=generator)
    rows = (oy[:, None] + torch.arange(h, device=data.device))[:, :, None]          # n,h,1
    cols = (ox[:, None] + torch.arange(w, device=data.device))[:, None, :]          # n,1,w
    batch = torch.arange(n, device=data.device)[:, None, None]
    cropped = padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)     # n,c,h,w
    flip = torch.rand(n, device=data.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped).contiguous()


def _loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    # Same sampler and generator as before; a tensor-backed dataset returns whole
    # batches from __getitems__, so collation is the identity (same values and order).
    generator = torch.Generator().manual_seed(seed)
    extra = {"collate_fn": _identity} if supports_gather(dataset) else {}
    return DataLoader(dataset, batch_size=max(1, min(batch_size, len(dataset))), shuffle=shuffle, generator=generator, num_workers=0, **extra)


@torch.no_grad()
def evaluate(model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device,
             classes: int = 10, mapping: list[int] | None = None) -> dict[str, float]:
    """Test metrics. Counting is vectorized (bincount, lookup table) instead of the
    earlier per-example Python loop; the integer counts and the summed loss are
    identical."""
    model.eval()
    loss_total = 0.0
    lookup = torch.as_tensor(mapping if mapping is not None else [LABEL_MAP[k] for k in range(len(LABEL_MAP))], device=device)
    correct_t = torch.zeros((), dtype=torch.long, device=device)
    mapped_t = torch.zeros((), dtype=torch.long, device=device)
    class_correct_t = torch.zeros(classes, dtype=torch.long, device=device)
    class_total_t = torch.zeros(classes, dtype=torch.long, device=device)
    total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for data, target in _loader(dataset, batch_size, False, 0):
        data, target = data.to(device), torch.as_tensor(target, device=device, dtype=torch.long)
        output = model(data)
        prediction = output.argmax(dim=1)
        loss_total += float(criterion(output, target))
        hit = prediction == target
        correct_t += hit.sum()
        total += len(target)
        mapped_t += (prediction == lookup[target]).sum()
        class_total_t += torch.bincount(target, minlength=classes)
        class_correct_t += torch.bincount(target[hit], minlength=classes)
    correct, mapped_success, mapped_eligible = int(correct_t), int(mapped_t), total
    class_correct, class_total = class_correct_t.cpu().numpy(), class_total_t.cpu().numpy()
    valid = class_total > 0
    per_class = np.divide(class_correct[valid], class_total[valid]) if valid.any() else np.asarray([0.0])
    return {
        "loss": loss_total / max(total, 1),
        "accuracy": correct / max(total, 1),
        "asr": mapped_success / max(mapped_eligible, 1),
        "macro_class_accuracy": float(per_class.mean()),
        "worst_class_accuracy": float(per_class.min()),
    }


def _evaluation_subset(dataset: Dataset, fraction: float, seed: int) -> Dataset:
    if fraction >= 1:
        return dataset
    count = max(1, int(round(len(dataset) * fraction)))
    rng = np.random.default_rng(seed)
    return Subset(dataset, sorted(int(x) for x in rng.choice(len(dataset), count, replace=False)))


def train_local(
    cfg: ExperimentConfig,
    model_template: nn.Module,
    global_state: dict[str, torch.Tensor],
    dataset: Dataset,
    client_id: int,
    round_index: int,
    attacked: bool,
    device: torch.device,
) -> ClientResult:
    local_seed = cfg.seed * 1_000_003 + round_index * 10_007 + client_id * 101
    seed_everything(local_seed)
    training_data: Dataset = dataset
    poisoned_examples = 0
    if attacked:
        poisoned = PartiallyPoisonedDataset(dataset, cfg.label_poison_fraction, local_seed + 17, label_map(cfg.dataset))
        training_data = poisoned
        poisoned_examples = poisoned.poisoned_examples

    # The report evaluates the pre-training global model using the same labels visible
    # to local training in this client-round, matching the submitted method. The
    # adaptive "clean_labels" attacker instead reports accuracy on its unflipped labels,
    # which is what an honest client with the same data would report.
    model = copy.deepcopy(model_template).to(device)
    model.load_state_dict(global_state)
    report_source = dataset if (attacked and cfg.report_strategy == "clean_labels") else training_data
    eval_data = _evaluation_subset(report_source, cfg.eval_fraction, local_seed + 23)
    _sync(device)
    eval_started = time.perf_counter()
    reported_accuracy, class_correct, class_count = _report_accuracy(model, eval_data, cfg.test_batch_size, device, num_classes(cfg.dataset))
    _sync(device)
    eval_seconds = time.perf_counter() - eval_started

    train_started = time.perf_counter()
    model.train()
    batch_norm_layers = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    augment_generator = None
    if cfg.augment:
        augment_generator = torch.Generator(device=device).manual_seed(local_seed + 31)
    use_amp = cfg.amp and device.type == "cuda"
    for local_epoch in range(cfg.local_epochs):
        loader = _loader(training_data, cfg.local_batch_size, True, local_seed + local_epoch)
        for data, target in loader:
            data, target = data.to(device), torch.as_tensor(target, device=device, dtype=torch.long)
            if augment_generator is not None:
                data = _augment_batch(data, augment_generator)
            optimizer.zero_grad(set_to_none=True)
            # CIFAR-10 ResNet reaches 1×1 activations. A singleton batch can
            # still train its weights using the BatchNorm running statistics.
            singleton = len(target) == 1
            if singleton:
                for layer in batch_norm_layers:
                    layer.eval()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = criterion(model(data), target)
            if singleton:
                for layer in batch_norm_layers:
                    layer.train()
            loss.backward()
            optimizer.step()
            # Kept on the device; read back once below (same float32 values, no per-step sync).
            losses.append(loss.detach())
    _sync(device)
    train_seconds = time.perf_counter() - train_started
    losses = torch.stack(losses).cpu().tolist()
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model
    return ClientResult(client_id, state, float(np.mean(losses)), reported_accuracy, attacked, poisoned_examples,
                        eval_seconds, train_seconds, len(eval_data), class_correct, class_count)


CLIENT_HISTORY_FIELDS = (
    "round", "client", "attacker", "selected", "excluded", "raw_report", "effective_report",
    "consistency_similarity", "inconsistent", "trust", "counter", "aggregation_weight", "local_loss",
)


def _append_client_history(path: Path, rows: list[dict[str, Any]]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLIENT_HISTORY_FIELDS, restval="")
        if new_file: writer.writeheader()
        writer.writerows(rows)
        # Make the history durable before the checkpoint records this round.
        handle.flush()
        os.fsync(handle.fileno())


def _truncate_client_history(path: Path, start_round: int) -> None:
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        kept = [row for row in csv.DictReader(handle) if row.get("round", "").isdigit() and int(row["round"]) < start_round]
    with _durable_write(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLIENT_HISTORY_FIELDS, restval="", extrasaction="ignore")
        writer.writeheader(); writer.writerows(kept)


def _peak_rss_mb() -> float | str:
    try:
        import resource  # POSIX: ru_maxrss is KiB on Linux
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        try:
            import psutil
            info = psutil.Process().memory_info()
            return getattr(info, "peak_wset", info.rss) / 2**20
        except Exception:
            return ""


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


NUM_CLASSES = len(LABEL_MAP)  # MNIST / CIFAR-10; per-dataset value: config.num_classes


@torch.no_grad()
def _report_accuracy(model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device,
                     classes: int = NUM_CLASSES) -> tuple[float, np.ndarray, np.ndarray]:
    """What a real client computes for its report: accuracy, plus per-class correct
    and sample counts (two K-vectors of small integers) from the same forward pass.
    Same batches and predictions as `evaluate`, so the accuracy value is identical."""
    model.eval()
    class_correct = torch.zeros(classes, dtype=torch.long, device=device)
    class_count = torch.zeros(classes, dtype=torch.long, device=device)
    for data, target in _loader(dataset, batch_size, False, 0):
        data, target = data.to(device), torch.as_tensor(target, device=device, dtype=torch.long)
        hit = (model(data).argmax(dim=1) == target).long()
        class_correct.index_add_(0, target, hit)
        class_count.index_add_(0, target, torch.ones_like(target))
    correct, count = class_correct.cpu().numpy(), class_count.cpu().numpy()
    return int(correct.sum()) / max(int(count.sum()), 1), correct, count


def _attack_occurs(cfg: ExperimentConfig, client_id: int, round_index: int) -> bool:
    if round_index < cfg.attack_start_round:
        return False
    rng = np.random.default_rng(cfg.seed * 2_000_033 + round_index * 20_011 + client_id * 211)
    return bool(rng.random() < cfg.attack_round_probability)


def _confusion(detected: set[int], attackers: set[int], num_clients: int) -> dict[str, float]:
    universe = set(range(num_clients))
    tp = len(detected & attackers); fp = len(detected - attackers)
    fn = len(attackers - detected); tn = len((universe - attackers) - detected)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def _normalize_trust(trust: dict[int, float], excluded: set[int]) -> None:
    for client_id in excluded:
        trust[client_id] = 0.0
    eligible = [i for i in trust if i not in excluded]
    total = sum(max(0.0, trust[i]) for i in eligible)
    if not eligible:
        raise RuntimeError("AntiFLipper excluded every client")
    if total <= 1e-15:
        uniform = 1.0 / len(eligible)
        for i in eligible:
            trust[i] = uniform
        return
    for i in eligible:
        trust[i] = max(0.0, trust[i]) / total


def _update_trust(
    cfg: ExperimentConfig,
    reports: dict[int, float],
    trust: dict[int, float],
    counters: dict[int, int],
    excluded: set[int],
    round_index: int,
    detection_round: dict[int, int],
    forced_flags: set[int] | None = None,
) -> None:
    """forced_flags: clients whose report failed the AntiFLipper-CC cross-check this
    round. They are flagged exactly as if their trust were below threshold, so the
    same counter that tolerates transient non-IID deviations decides exclusion."""
    forced_flags = forced_flags or set()
    if not reports:
        raise RuntimeError("No eligible accuracy reports")
    uses_reports = cfg.method in REPORT_METHODS
    if uses_reports:
        average = float(np.mean(list(reports.values())))
        for client_id, accuracy in reports.items():
            difference = accuracy - average
            magnitude = abs(difference) if cfg.trust_update == "linear" else difference * difference
            trust[client_id] = max(0.0, trust[client_id] + (cfg.eta * magnitude if difference >= 0 else -cfg.eta * magnitude))
    _normalize_trust(trust, excluded)

    if round_index < cfg.grace_rounds:
        return
    # Trust is normalized over all non-excluded clients, so the relative threshold scales
    # by their count, not by how many were sampled this round. With full participation
    # the two are equal (previous runs unchanged); with partial participation the
    # sampled count would make every client look under-trusted.
    n_eligible = len(trust) - len(excluded)
    newly_excluded: set[int] = set()
    for client_id in reports:
        if uses_reports:
            below = (n_eligible * trust[client_id] < cfg.rho_threshold) if cfg.threshold_mode == "relative" else (trust[client_id] < cfg.absolute_threshold)
        else:
            below = False
        below = below or client_id in forced_flags
        if cfg.counter_mode == "none":
            counters[client_id] = cfg.counter_threshold if below else 0
        elif below:
            counters[client_id] += 1
        elif cfg.counter_mode == "consecutive":
            counters[client_id] = 0
        if counters[client_id] >= cfg.counter_threshold:
            newly_excluded.add(client_id)
    # Exclusion budget: never exclude more than max_exclusion_fraction of all clients.
    # If more clients qualify, the lowest-trust ones go first; the rest keep their
    # counters and stay candidates. With the default 1.0 this is a no-op.
    budget = int(np.floor(cfg.max_exclusion_fraction * len(trust) + 1e-9)) - len(excluded)
    if len(newly_excluded) > budget:
        newly_excluded = set(sorted(newly_excluded, key=lambda i: (trust[i], i))[:max(0, budget)])
    for client_id in newly_excluded:
        detection_round.setdefault(client_id, round_index)
    excluded.update(newly_excluded)
    _normalize_trust(trust, excluded)


def _report_bytes(method: str, classes: int = NUM_CLASSES) -> int:
    """Extra upload over FedAvg per client and round: one float32 accuracy, plus two
    int32 K-vectors (per-class correct and count) for the class-residual methods."""
    if method in CR_METHODS:
        return 4 + 2 * 4 * classes
    return 4 if method in REPORT_METHODS else 0


def _class_residuals(results: list["ClientResult"], trust: dict[int, float], leave_one_out: bool = False) -> dict[int, float]:
    """Class-conditional residual of each report (antiflipper_cr*).

    a_hat[k] is the global model's accuracy on class k pooled over the reporting clients,
    weighted by their current trust (so down-weighted clients count less). A client's
    expected accuracy is a_hat averaged over its own label mix; the residual is what it
    reported minus that expectation. An honest client holding hard or rare classes has a
    low expectation too (residual ~ 0); a flipper whose images of class k carry label
    pi(k) scores ~0 on labels the model otherwise gets right (residual << 0).
    """
    correct = np.stack([x.class_correct for x in results]).astype(float)
    count = np.stack([x.class_count for x in results]).astype(float)
    weights = np.asarray([max(trust.get(x.client_id, 0.0), 0.0) for x in results])
    if weights.sum() <= 0:
        weights = np.ones(len(results))
    pooled_count = weights @ count
    pooled_correct = weights @ correct
    defined = pooled_count > 0
    class_accuracy = np.zeros(count.shape[1])
    class_accuracy[defined] = pooled_correct[defined] / pooled_count[defined]
    residuals: dict[int, float] = {}
    for row, result in enumerate(results):
        if leave_one_out:
            # class_reference="loo": the reference for client i is pooled over the other
            # clients only. Classes nobody else holds drop out of i's expectation.
            others_count = pooled_count - weights[row] * count[row]
            defined = others_count > 1e-12
            class_accuracy = np.zeros(count.shape[1])
            class_accuracy[defined] = (pooled_correct - weights[row] * correct[row])[defined] / others_count[defined]
        mask = defined & (count[row] > 0)
        total = count[row, mask].sum()
        expected = float(count[row, mask] @ class_accuracy[mask] / total) if total > 0 else result.reported_accuracy
        residuals[result.client_id] = result.reported_accuracy - expected
    return residuals


def _update_cc_v2(
    cfg: ExperimentConfig,
    reports: dict[int, float],
    inconsistent: set[int],
    previous_reports: dict[int, float],
    trust: dict[int, float],
    counters: dict[int, int],
    round_index: int,
) -> set[int]:
    if round_index >= cfg.grace_rounds:
        for client_id, score in reports.items():
            if client_id in inconsistent:
                # An upward jump can strengthen an update-based strike. A report
                # alone cannot create or cancel a strike.
                previous = previous_reports.get(client_id)
                extra = previous is not None and score - previous > 0.05
                counters[client_id] = min(cfg.counter_threshold, counters[client_id] + 1 + int(extra))
            else:
                counters[client_id] = max(0, counters[client_id] - 1)
    previous_reports.clear()
    previous_reports.update(reports)
    raw_weights = {i: 0.5 ** min(strikes, 16) for i, strikes in counters.items()}
    total = sum(raw_weights.values())
    trust.update({i: weight / total for i, weight in raw_weights.items()})
    return {i for i, strikes in counters.items() if strikes == cfg.counter_threshold}


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


@contextmanager
def _durable_write(path: Path, mode: str, **kwargs: Any):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open(mode, **kwargs) as handle:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _atomic_torch_save(value: Any, path: Path) -> None:
    with _durable_write(path, "wb") as handle:
        torch.save(value, handle)


def remove_completed_checkpoint(path: Path) -> None:
    try:
        path.unlink()
        _sync_directory(path.parent)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"Could not clean up checkpoint {path}: {exc}")


def _write_rows(path: Path, rows: list[dict[str, Any]], durable: bool = False) -> None:
    temporary = path.with_suffix(".tmp")
    if not rows:
        temporary.write_text("", encoding="utf-8")
    else:
        # Union of keys: rows restored from an older checkpoint may lack newer columns.
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader(); writer.writerows(rows)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
    os.replace(temporary, path)


def _checkpoint_payload(
    round_index: int,
    model: nn.Module,
    trust: dict[int, float],
    counters: dict[int, int],
    excluded: set[int],
    detection_round: dict[int, int],
    rows: list[dict[str, Any]],
    aggregator_state: AggregatorState,
    previous_reports: dict[int, float],
) -> dict[str, Any]:
    return {
        "next_round": round_index + 1,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "trust": trust, "counters": counters, "excluded": excluded,
        "detection_round": detection_round, "rows": rows,
        **({"previous_reports": previous_reports} if previous_reports else {}),
        "aggregator_state": aggregator_state.state_dict(),
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def run_experiment(
    cfg: ExperimentConfig,
    job_dir: Path,
    resume: bool = True,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    cfg.validate(); job_dir.mkdir(parents=True, exist_ok=True)
    _sync_directory(job_dir.parent)
    cfg.save(job_dir / "config.json")
    checkpoint_path = job_dir / "checkpoint.pt"
    metrics_path = job_dir / "round_metrics.csv"
    state_path = job_dir / "state.json"
    state_path.write_text(json.dumps({"status": "running", "job_id": cfg.job_id, "started_at": time.time()}, indent=2), encoding="utf-8")
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    data: FederatedData = build_federated_data(cfg, device)
    classes, mapping = num_classes(cfg.dataset), label_map(cfg.dataset)
    model = create_model(cfg.dataset, cfg.model).to(device)
    parameter_keys = tuple(name for name, param in model.named_parameters() if param.requires_grad)
    attackers_count = int(cfg.malicious_client_fraction * cfg.num_clients)
    attacker_rng = np.random.default_rng(cfg.seed + 307)
    attackers = set(int(x) for x in attacker_rng.choice(cfg.num_clients, attackers_count, replace=False)) if attackers_count else set()

    # Identity and partition invariants required by the methodology audit.
    assert set(data.clients) == set(range(cfg.num_clients))
    assert set(data.partition_indices) == set(data.clients)
    assert all(data.clients[i].indices == data.partition_indices[i] for i in data.clients)
    partition_metadata = {
        "client_sizes": {str(i): len(indices) for i, indices in data.partition_indices.items()},
        "client_index_sha256": {str(i): hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest() for i, indices in data.partition_indices.items()},
        "root_size": len(data.root) if data.root is not None else 0,
        "root_index_sha256": hashlib.sha256(np.asarray(data.root.indices, dtype=np.int64).tobytes()).hexdigest() if data.root is not None else None,
        "attackers": sorted(attackers),
    }
    (job_dir / "partition_metadata.json").write_text(json.dumps(partition_metadata, indent=2), encoding="utf-8")

    trust = {i: 1.0 / cfg.num_clients for i in range(cfg.num_clients)}
    counters = {i: 0 for i in range(cfg.num_clients)}
    excluded: set[int] = set()
    detection_round: dict[int, int] = {}
    previous_reports: dict[int, float] = {}
    rows: list[dict[str, Any]] = []
    aggregator_state = AggregatorState()
    start_round = 0
    if resume and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        start_round = int(payload["next_round"]); model.load_state_dict(payload["model"])
        trust = payload["trust"]; counters = payload["counters"]; excluded = set(payload["excluded"])
        detection_round = payload["detection_round"]; rows = payload["rows"]
        previous_reports = payload.get("previous_reports", {})
        aggregator_state.load_state_dict(payload["aggregator_state"])
        random.setstate(payload["python_rng"]); np.random.set_state(payload["numpy_rng"]); torch.set_rng_state(payload["torch_rng"])
        if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        _write_rows(metrics_path, rows, durable=start_round == cfg.rounds)
        print(f"Resuming {cfg.job_id} from checkpoint after round {start_round}/{cfg.rounds}")

    history_path = job_dir / "client_history.csv"
    # Drop history rows of rounds that will be re-run (written after the last checkpoint).
    _truncate_client_history(history_path, start_round)
    model_bytes = 4 * sum(v.numel() for v in model.state_dict().values() if torch.is_floating_point(v))

    run_started = time.perf_counter()
    try:
        for round_index in range(start_round, cfg.rounds):
            # Parallel workers use this cooperative stop point so Ctrl+C waits only
            # for the current round and preserves the last atomic checkpoint.
            if stop_requested is not None and stop_requested():
                raise KeyboardInterrupt
            round_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            eligible = sorted(set(range(cfg.num_clients)) - excluded)
            count = max(1, int(round(cfg.participation * len(eligible))))
            selection_rng = np.random.default_rng(cfg.seed * 3_000_017 + round_index)
            selected = sorted(int(x) for x in selection_rng.choice(eligible, count, replace=False))
            global_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            client_results: list[ClientResult] = []
            for client_id in selected:
                attacked = client_id in attackers and _attack_occurs(cfg, client_id, round_index)
                client_results.append(train_local(cfg, model, global_cpu, data.clients[client_id], client_id, round_index, attacked, device))

            reports = {x.client_id: x.reported_accuracy for x in client_results}
            raw_reports = dict(reports)
            similarities: dict[int, float] = {}
            # Server-side defense work before aggregation (trust update, cross-check) is
            # timed so AntiFLipper's reported cost is not just the weighted average.
            defense_started = time.perf_counter()
            if cfg.method in CR_METHODS:
                # Compare each client with the accuracy expected for its own label mix.
                reports = _class_residuals(client_results, trust, leave_one_out=cfg.class_reference == "loo")
            inconsistent_ids: list[int] = []
            if cfg.method in CONSISTENCY_METHODS:
                similarity_values, inconsistent = update_consistency([x.state for x in client_results], global_cpu, cfg.consistency_z)
                similarities = {x.client_id: float(v) for x, v in zip(client_results, similarity_values)}
                inconsistent_ids = [x.client_id for x, bad in zip(client_results, inconsistent) if bad]
                if inconsistent_ids and cfg.method in REPORT_REPLACEMENT_METHODS:
                    # A report that disagrees with the client's own update is not believed:
                    # it is replaced with the round's worst report before the trust update.
                    floor = min(reports.values())
                    for client_id in inconsistent_ids:
                        reports[client_id] = floor
            v2_flagged: set[int] = set()
            if cfg.method == CC_V2:
                v2_flagged = _update_cc_v2(cfg, reports, set(inconsistent_ids), previous_reports, trust, counters, round_index)
                for client_id in v2_flagged:
                    detection_round.setdefault(client_id, round_index)
                admitted = client_results
            elif cfg.method in HARD_EXCLUSION_METHODS:
                _update_trust(cfg, reports, trust, counters, excluded, round_index, detection_round, set(inconsistent_ids))
                admitted = [x for x in client_results if x.client_id not in excluded]
            else:
                admitted = client_results
            pre_aggregation_seconds = time.perf_counter() - defense_started
            if not admitted:
                raise RuntimeError("No client updates remain for aggregation")

            root_state = None
            root_training_seconds = 0.0
            if cfg.method == "fltrust":
                if data.root is None:
                    raise RuntimeError("FLTrust root data missing")
                root_started = time.perf_counter()
                root_state = train_local(cfg, model, global_cpu, data.root, -1, round_index, False, device).state
                root_training_seconds = time.perf_counter() - root_started

            if device.type == "cuda": torch.cuda.synchronize()
            aggregation_started = time.perf_counter()
            new_state, method_weights = aggregate(
                cfg.method, [x.state for x in admitted], global_cpu, [x.client_id for x in admitted],
                cfg.malicious_client_fraction, aggregator_state,
                trust_weights=([trust[x.client_id] * (len(data.clients[x.client_id]) if cfg.trust_weighting == "samples" else 1)
                                for x in admitted] if cfg.method in ANTIFLIPPER_METHODS
                               else [len(data.clients[x.client_id]) for x in admitted] if cfg.method == "fedavg_weighted"
                               else None),
                root_state=root_state, seed=cfg.seed + round_index, parameter_keys=parameter_keys,
            )
            if device.type == "cuda": torch.cuda.synchronize()
            aggregation_seconds = time.perf_counter() - aggregation_started
            model.load_state_dict(new_state)
            _sync(device); test_started = time.perf_counter()
            test = evaluate(model, data.test, cfg.test_batch_size, device, classes, mapping)
            _sync(device); test_eval_seconds = time.perf_counter() - test_started
            if cfg.method == "flame" and not np.isfinite(test["loss"]):
                raise ValueError(f"FLAME produced non-finite test loss in round {round_index + 1}")
            confusion = _confusion(v2_flagged if cfg.method == CC_V2 else excluded, attackers, cfg.num_clients)
            # Selectors flag zero-weight clients. AntiFlipper variants also track
            # cumulative exclusions or the current v2 strike threshold.
            weights_array = np.asarray(method_weights, dtype=float).reshape(-1)
            flagged = {x.client_id for x, w in zip(admitted, weights_array) if w <= 1e-12} if len(weights_array) == len(admitted) else set()
            if cfg.method in ANTIFLIPPER_METHODS:
                flagged |= excluded | v2_flagged
            round_confusion = _confusion(flagged, attackers, cfg.num_clients) if cfg.method in DETECTING_METHODS else None
            malicious_delays = [detection_round[i] for i in attackers if i in detection_round]
            row = {
                "round": round_index, **test,
                "local_loss": float(np.mean([x.local_loss for x in client_results])),
                # Client-side cost of the accuracy report (one forward pass over the local
                # evaluation data) vs. the local training it accompanies.
                "client_eval_seconds": float(np.mean([x.eval_seconds for x in client_results])),
                "client_train_seconds": float(np.mean([x.train_seconds for x in client_results])),
                "client_eval_overhead": float(np.sum([x.eval_seconds for x in client_results]) / max(np.sum([x.train_seconds for x in client_results]), 1e-12)),
                "client_eval_samples": float(np.mean([x.eval_samples for x in client_results])),
                "client_eval_seconds_max": float(np.max([x.eval_seconds for x in client_results])),
                "client_train_seconds_max": float(np.max([x.train_seconds for x in client_results])),
                # Peak GPU memory of this worker process during the round (one process per job).
                "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else "",
                "peak_gpu_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else "",
                # Server aggregation runs on CPU: peak resident memory of the process so far.
                "peak_process_rss_mb": _peak_rss_mb(),
                # Communication: every selected client downloads the global model and uploads
                # its update (+4-byte accuracy scalar for report-based methods).
                "download_bytes": len(selected) * model_bytes,
                "upload_bytes": len(selected) * (model_bytes + _report_bytes(cfg.method, classes)),
                "test_eval_seconds": test_eval_seconds,
                "selected_clients": len(selected), "aggregated_clients": len(admitted), "excluded_clients": len(excluded),
                "attacked_client_rounds": sum(x.attacked for x in client_results),
                "poisoned_examples": sum(x.poisoned_examples for x in client_results),
                "aggregation_seconds": aggregation_seconds,
                "pre_aggregation_seconds": pre_aggregation_seconds,
                "defense_seconds": pre_aggregation_seconds + aggregation_seconds,
                "root_training_seconds": root_training_seconds,
                "round_seconds": time.perf_counter() - round_started,
                "mean_method_weight": float(np.mean(method_weights)),
                "inconsistent_reports": len(inconsistent_ids),
                "inconsistent_attackers": len(set(inconsistent_ids) & attackers),
                **confusion,
                **{f"round_{k}": ("" if round_confusion is None else v) for k, v in (round_confusion or _confusion(set(), set(), 1)).items()},
                "mean_detection_round": float(np.mean(malicious_delays)) if malicious_delays else "",
            }
            rows.append(row)
            # One row per client per round, for trust/report/similarity trajectory plots.
            local_loss = {x.client_id: x.local_loss for x in client_results}
            weight_of = {x.client_id: float(w) for x, w in zip(admitted, weights_array)} if len(weights_array) == len(admitted) else {}
            if cfg.method == CC_V2:
                row["attacker_weight_fraction"] = sum(weight_of.get(i, 0.0) for i in attackers) / sum(weight_of.values())
            _append_client_history(history_path, [{
                "round": round_index, "client": i, "attacker": int(i in attackers),
                "selected": int(i in reports), "excluded": int(i in excluded),
                "raw_report": raw_reports.get(i, ""), "effective_report": reports.get(i, ""),
                "consistency_similarity": similarities.get(i, ""), "inconsistent": int(i in inconsistent_ids),
                "trust": trust[i] if cfg.method in ANTIFLIPPER_METHODS else "",
                "counter": counters[i] if cfg.method in ANTIFLIPPER_METHODS else "",
                "aggregation_weight": weight_of.get(i, 0.0), "local_loss": local_loss.get(i, ""),
            } for i in range(cfg.num_clients)])
            _write_rows(metrics_path, rows, durable=round_index + 1 == cfg.rounds)
            (job_dir / "latest_detection.json").write_text(json.dumps({
                "attackers": sorted(attackers), "excluded": sorted(excluded), "detection_round": detection_round,
                "trust": trust, "counters": counters,
            }, indent=2), encoding="utf-8")
            if (round_index + 1) % cfg.checkpoint_every == 0 or round_index + 1 == cfg.rounds:
                _atomic_torch_save(_checkpoint_payload(round_index, model, trust, counters, excluded, detection_round, rows, aggregator_state, previous_reports), checkpoint_path)

        final = rows[-1]
        last_window = rows[-min(10, len(rows)):]

        def _mean(key: str) -> float | None:
            values = [float(x[key]) for x in rows if x.get(key, "") != ""]
            return float(np.mean(values)) if values else None

        def _max(key: str) -> float | None:
            values = [float(x[key]) for x in rows if x.get(key, "") != ""]
            return max(values) if values else None

        detecting = cfg.method in DETECTING_METHODS
        # AntiFLipper's final decision is its cumulative exclusion set; per-round
        # selectors (Krum, LFighter, FLTrust, ...) are judged on their last-round choice.
        final_detection = (
            {k: final[k] for k in ("precision", "recall", "f1", "fpr")} if cfg.method in ANTIFLIPPER_METHODS
            else {k: final[f"round_{k}"] for k in ("precision", "recall", "f1", "fpr")} if detecting
            else {k: None for k in ("precision", "recall", "f1", "fpr")}
        )
        parameter_count = sum(v.numel() for v in model.state_dict().values() if torch.is_floating_point(v))
        model_bytes = 4 * parameter_count
        summary = {
            "job_id": cfg.job_id, "status": "completed", "config_hash": cfg.config_hash,
            "final_accuracy": final["accuracy"], "last10_accuracy_mean": float(np.mean([x["accuracy"] for x in last_window])),
            "last10_accuracy_std": float(np.std([x["accuracy"] for x in last_window], ddof=1)) if len(last_window) > 1 else 0.0,
            "final_asr": final["asr"], "accuracy_auc": float(np.mean([x["accuracy"] for x in rows])),
            "final_precision": final_detection["precision"], "final_recall": final_detection["recall"],
            "final_f1": final_detection["f1"], "final_fpr": final_detection["fpr"],
            "mean_round_precision": _mean("round_precision") if detecting else None,
            "mean_round_recall": _mean("round_recall") if detecting else None,
            "mean_round_f1": _mean("round_f1") if detecting else None,
            "mean_round_fpr": _mean("round_fpr") if detecting else None,
            "honest_excluded": len(excluded - attackers), "attackers_excluded": len(excluded & attackers),
            "mean_aggregation_seconds": float(np.mean([x["aggregation_seconds"] for x in rows])),
            "mean_defense_seconds": _mean("defense_seconds"),
            "mean_root_training_seconds": _mean("root_training_seconds"),
            # Per-client upload per round: full model (float32) for everyone, plus one
            # float32 accuracy scalar for AntiFLipper variants.
            "model_parameters": parameter_count,
            "upload_bytes_per_client_round": model_bytes + _report_bytes(cfg.method, classes),
            "final_surviving_clients": cfg.num_clients - len(excluded),
            "mean_round_seconds": float(np.mean([x["round_seconds"] for x in rows])),
            # Rounds restored from a pre-timing checkpoint lack these columns; _mean skips them.
            "mean_client_eval_seconds": _mean("client_eval_seconds"),
            "mean_client_train_seconds": _mean("client_train_seconds"),
            "mean_client_eval_overhead": _mean("client_eval_overhead"),
            "peak_gpu_memory_mb": _max("peak_gpu_memory_mb"),
            "peak_gpu_reserved_mb": _max("peak_gpu_reserved_mb"),
            "peak_process_rss_mb": _max("peak_process_rss_mb"),
            "max_client_eval_seconds": _max("client_eval_seconds_max"),
            "max_client_train_seconds": _max("client_train_seconds_max"),
            "mean_test_eval_seconds": _mean("test_eval_seconds"),
            "total_upload_bytes": sum(float(x.get("upload_bytes") or 0) for x in rows),
            "total_download_bytes": sum(float(x.get("download_bytes") or 0) for x in rows),
            # Detection delay: mean exclusion round over caught attackers, and the first
            # round by which every attacker was excluded (None if never).
            "mean_detection_round": float(np.mean([detection_round[i] for i in attackers if i in detection_round])) if any(i in detection_round for i in attackers) else None,
            "full_detection_round": max(detection_round[i] for i in attackers) if attackers and all(i in detection_round for i in attackers) else None,
            "first_honest_exclusion_round": min((detection_round[i] for i in excluded - attackers), default=None),
            "total_seconds": time.perf_counter() - run_started, "attackers": sorted(attackers), "excluded": sorted(excluded),
            "detection_round": detection_round, "device": str(device), "torch_version": torch.__version__, "platform": platform.platform(),
        }
        if cfg.method == CC_V2:
            summary["mean_attacker_weight_fraction"] = _mean("attacker_weight_fraction")
        with _durable_write(job_dir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        with _durable_write(state_path, "w", encoding="utf-8") as handle:
            json.dump({"status": "completed", "job_id": cfg.job_id, "finished_at": time.time()}, handle, indent=2)
    except KeyboardInterrupt:
        state_path.write_text(json.dumps({"status": "interrupted", "job_id": cfg.job_id, "interrupted_at": time.time()}, indent=2), encoding="utf-8")
        raise
    except BaseException as exc:
        (job_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        state_path.write_text(json.dumps({"status": "failed", "job_id": cfg.job_id, "error": repr(exc), "failed_at": time.time()}, indent=2), encoding="utf-8")
        raise
    remove_completed_checkpoint(checkpoint_path)
    return summary
