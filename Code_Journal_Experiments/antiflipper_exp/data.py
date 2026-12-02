from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset

from .attacks import IndexedDataset
from .config import ExperimentConfig


@dataclass
class FederatedData:
    train: Dataset
    test: Dataset
    clients: dict[int, IndexedDataset]
    root: IndexedDataset | None
    partition_indices: dict[int, list[int]]


class TensorImageDataset(Dataset):
    """A fully transformed image dataset held as two tensors (optionally on the GPU).

    Built once from the torchvision dataset by applying its own transform to every
    example, so each image tensor is bit-identical to what the per-sample path returned.
    Supports batched gather() (see attacks.py) and keeps `targets` for partitioning."""

    fast = True

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images
        self.labels = labels
        self.targets = labels.cpu().numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]

    def gather(self, indices: torch.Tensor):
        indices = indices.to(self.images.device, non_blocking=True)
        return self.images[indices], self.labels[indices]

    def __getitems__(self, indices: list[int]):
        return self.gather(torch.as_tensor(indices, dtype=torch.long))


def _targets(dataset: Dataset) -> np.ndarray:
    values = getattr(dataset, "targets", None)
    if values is not None:
        return np.asarray(values, dtype=np.int64)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


_NORMALIZATION = {
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def _torchvision(cfg: ExperimentConfig) -> tuple[Dataset, Dataset]:
    from torchvision import datasets, transforms

    root = Path(cfg.data_root)
    if cfg.dataset == "MNIST":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        return (
            datasets.MNIST(root / "mnist", train=True, download=True, transform=transform),
            datasets.MNIST(root / "mnist", train=False, download=True, transform=transform),
        )
    mean, std = _NORMALIZATION[cfg.dataset]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    cls, folder = (datasets.CIFAR10, "cifar10") if cfg.dataset == "CIFAR10" else (datasets.CIFAR100, "cifar100")
    return (
        cls(root / folder, train=True, download=True, transform=transform),
        cls(root / folder, train=False, download=True, transform=transform),
    )


def _materialize(dataset: Dataset, path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Transformed tensors of a torchvision dataset, cached on disk (written atomically)."""
    if path.exists():
        value = torch.load(path, map_location="cpu", weights_only=True)
        return value["images"], value["labels"]
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    labels = torch.as_tensor(_targets(dataset), dtype=torch.long)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save({"images": images, "labels": labels}, temporary)
    os.replace(temporary, path)
    return images, labels


# One copy per worker process and device, reused by every job that process runs.
_CACHE: dict[tuple[str, str, str], tuple[Dataset, Dataset]] = {}


def _load(cfg: ExperimentConfig, device: torch.device | None = None) -> tuple[Dataset, Dataset]:
    if cfg.dataset == "SYNTHETIC":
        generator = torch.Generator().manual_seed(cfg.seed)
        x_train = torch.randn(240, 1, 28, 28, generator=generator)
        y_train = torch.arange(240) % 10
        x_test = torch.randn(100, 1, 28, 28, generator=generator)
        y_test = torch.arange(100) % 10
        return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)
    if device is None or os.environ.get("ANTIFLIPPER_TENSOR_CACHE", "1") == "0":
        return _torchvision(cfg)
    key = (cfg.dataset, str(Path(cfg.data_root).resolve()), str(device))
    if key not in _CACHE:
        train, test = _torchvision(cfg)
        cache_root = Path(cfg.data_root) / "tensor_cache"
        parts = []
        for split, dataset in (("train", train), ("test", test)):
            images, labels = _materialize(dataset, cache_root / f"{cfg.dataset.lower()}_{split}.pt")
            parts.append(TensorImageDataset(images.to(device), labels.to(device)))
        _CACHE[key] = (parts[0], parts[1])
    return _CACHE[key]


def prepare_cache(dataset: str, data_root: str = "data") -> None:
    """Download and materialize the tensor cache once, before parallel workers start."""
    cfg = ExperimentConfig("prepare", dataset, "IID", "fedavg", 0, rounds=1, num_clients=2, data_root=data_root)
    train, test = _torchvision(cfg)
    for split, value in (("train", train), ("test", test)):
        images, labels = _materialize(value, Path(data_root) / "tensor_cache" / f"{dataset.lower()}_{split}.pt")
        print(f"{dataset} {split}: {tuple(images.shape)}, {int(labels.max()) + 1} classes")


def _reserve_root(labels: np.ndarray, per_class: int, rng: np.random.Generator) -> tuple[list[int], np.ndarray]:
    root: list[int] = []
    keep = np.ones(len(labels), dtype=bool)
    for cls in np.unique(labels):
        choices = np.flatnonzero(labels == cls)
        selected = rng.choice(choices, size=min(per_class, len(choices)), replace=False)
        root.extend(int(x) for x in selected)
        keep[selected] = False
    return root, np.flatnonzero(keep)


def _iid(indices: np.ndarray, n: int, rng: np.random.Generator) -> dict[int, list[int]]:
    shuffled = rng.permutation(indices)
    return {i: [int(x) for x in split] for i, split in enumerate(np.array_split(shuffled, n))}


def _dirichlet(indices: np.ndarray, labels: np.ndarray, n: int, alpha: float, rng: np.random.Generator) -> dict[int, list[int]]:
    # Retry until every client has enough data to form at least one normal batch.
    for _ in range(100):
        result = {i: [] for i in range(n)}
        for cls in np.unique(labels[indices]):
            class_indices = rng.permutation(indices[labels[indices] == cls])
            proportions = rng.dirichlet(np.full(n, alpha))
            cuts = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            for client_id, split in enumerate(np.split(class_indices, cuts)):
                result[client_id].extend(int(x) for x in split)
        if min(map(len, result.values())) >= 2:
            for value in result.values():
                rng.shuffle(value)
            return result
    raise RuntimeError("Could not construct a non-empty Dirichlet partition; increase alpha or reduce clients")


def build_federated_data(cfg: ExperimentConfig, device: torch.device | None = None) -> FederatedData:
    train, test = _load(cfg, device)
    labels = _targets(train)
    rng = np.random.default_rng(cfg.seed + 101)
    # Reserve the same balanced root subset for every method so matched-seed client
    # partitions contain exactly the same examples. Only FLTrust consumes the root set.
    root_indices, available = _reserve_root(labels, cfg.root_samples_per_class, rng)
    if cfg.distribution == "IID":
        partitions = _iid(available, cfg.num_clients, rng)
    else:
        partitions = _dirichlet(available, labels, cfg.num_clients, cfg.dirichlet_alpha, rng)
    clients = {i: IndexedDataset(train, idx) for i, idx in partitions.items()}
    root = IndexedDataset(train, root_indices)
    return FederatedData(train, test, clients, root, partitions)
