from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import LABEL_MAP

# Fast path (Dec 2026): datasets backed by a TensorImageDataset (data.py) expose
# gather(index_tensor) -> (images, labels) for a whole batch at once, on the device the
# tensors live on. Values, labels and batch order are identical to the per-sample path;
# it only removes per-example Python/PIL work. Datasets without a fast base fall back to
# the original per-sample behaviour.


def supports_gather(dataset: Dataset) -> bool:
    return bool(getattr(dataset, "fast", False))


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = [int(i) for i in indices]
        self._index_tensor: torch.Tensor | None = None

    @property
    def fast(self) -> bool:
        return supports_gather(self.base)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[self.indices[index]]

    def gather(self, local: torch.Tensor):
        if self._index_tensor is None:
            self._index_tensor = torch.as_tensor(self.indices, dtype=torch.long)
        return self.base.gather(self._index_tensor[local.cpu()])

    def __getitems__(self, indices: list[int]):
        if self.fast:
            return self.gather(torch.as_tensor(indices, dtype=torch.long))
        return [self[i] for i in indices]


class PartiallyPoisonedDataset(Dataset):
    """Deterministically permutes exactly a configured subset of local labels."""

    def __init__(self, base: Dataset, poison_fraction: float, seed: int, mapping: Sequence[int] | None = None) -> None:
        self.base = base
        count = int(round(len(base) * poison_fraction))
        rng = np.random.default_rng(seed)
        self.poisoned = set(int(i) for i in rng.choice(len(base), size=count, replace=False)) if count else set()
        self.mapping = list(mapping) if mapping is not None else [LABEL_MAP[k] for k in range(len(LABEL_MAP))]
        self._mask: torch.Tensor | None = None
        self._map_tensor: torch.Tensor | None = None

    @property
    def fast(self) -> bool:
        return supports_gather(self.base)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        x, y = self.base[index]
        label = int(y.item()) if torch.is_tensor(y) else int(y)
        if index in self.poisoned:
            label = self.mapping[label]
        return x, label

    def gather(self, local: torch.Tensor):
        x, y = self.base.gather(local)
        if self._mask is None:
            mask = torch.zeros(len(self.base), dtype=torch.bool)
            if self.poisoned:
                mask[torch.as_tensor(sorted(self.poisoned), dtype=torch.long)] = True
            self._mask = mask.to(y.device)
            self._map_tensor = torch.as_tensor(self.mapping, dtype=torch.long, device=y.device)
        flip = self._mask[local.to(y.device)]
        return x, torch.where(flip, self._map_tensor[y], y)

    def __getitems__(self, indices: list[int]):
        if self.fast:
            return self.gather(torch.as_tensor(indices, dtype=torch.long))
        return [self[i] for i in indices]

    @property
    def poisoned_examples(self) -> int:
        return len(self.poisoned)
