"""Datasets and loaders."""
from __future__ import annotations

import array
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .autograd import no_grad
from .functional import cat
from .tensor import Tensor, int32, tensor, _from_bytes


class Dataset:
    def __len__(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def __getitem__(self, i: int):  # pragma: no cover - abstract
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *tensors: Tensor):
        if not tensors or any(t.shape[0] != tensors[0].shape[0] for t in tensors):
            raise ValueError("tensors must share their first dimension")
        self.tensors = [t.detach().to("cpu").contiguous() for t in tensors]

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def __getitem__(self, i: int):
        return tuple(t[i] for t in self.tensors)


class DataLoader:
    """Mini-batches with seeded shuffling; ``state_dict`` allows exact resume."""

    def __init__(self, dataset: Dataset, batch_size: int = 1, shuffle: bool = False, seed: int = 0,
                 drop_last: bool = False, device: Optional[str] = None):
        self.dataset, self.batch_size, self.shuffle, self.seed = dataset, batch_size, shuffle, seed
        self.drop_last, self.device = drop_last, device
        self.epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def _order(self) -> List[int]:
        order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(self.seed * 1000003 + self.epoch).shuffle(order)
        return order

    def __iter__(self):
        order = self._order()
        with no_grad():
            for b in range(len(self)):
                idx = order[b * self.batch_size:(b + 1) * self.batch_size]
                samples = [self.dataset[i] for i in idx]
                cols = list(zip(*samples))
                batch = [cat([s.unsqueeze(0) for s in col], 0) for col in cols]
                yield tuple(t.to(self.device) if self.device else t for t in batch)
        self.epoch += 1

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "seed": self.seed}

    def load_state_dict(self, s: dict) -> None:
        self.epoch, self.seed = s["epoch"], s["seed"]


class TokenDataset:
    """Token corpus in the BioCompute/BioLLM ``.u32`` format (little-endian uint32)."""

    def __init__(self, tokens: Sequence[int], vocab_size: Optional[int] = None):
        self.tokens = array.array("i", tokens)
        if vocab_size is not None and self.tokens and (max(self.tokens) >= vocab_size or min(self.tokens) < 0):
            raise ValueError(f"token ids outside vocabulary of size {vocab_size}")

    @staticmethod
    def from_file(path: str, vocab_size: Optional[int] = None) -> "TokenDataset":
        raw = Path(path).read_bytes()
        if len(raw) % 4:
            raise ValueError(f"{path} is not a uint32 token file")
        a = array.array("I")
        a.frombytes(raw)
        if sys.byteorder != "little":
            a.byteswap()
        return TokenDataset(a.tolist(), vocab_size)

    def save(self, path: str) -> None:
        a = array.array("I", self.tokens)
        if sys.byteorder != "little":
            a.byteswap()
        Path(path).write_bytes(a.tobytes())

    def __len__(self) -> int:
        return len(self.tokens)

    def _make(self, starts: List[int], context: int, device) -> Tuple[Tensor, Tensor]:
        xs, ys = array.array("i"), array.array("i")
        for s in starts:
            xs.extend(self.tokens[s:s + context])
            ys.extend(self.tokens[s + 1:s + 1 + context])
        shape = (len(starts), context)
        return (_from_bytes(xs.tobytes(), int32, shape, int32, device, False),
                _from_bytes(ys.tobytes(), int32, shape, int32, device, False))

    def random_batch(self, batch: int, context: int, rng: random.Random, device=None) -> Tuple[Tensor, Tensor]:
        if len(self.tokens) <= context + 1:
            raise ValueError("corpus shorter than context + 1")
        return self._make([rng.randrange(len(self.tokens) - context - 1) for _ in range(batch)], context, device)

    def num_sequential_batches(self, batch: int, context: int) -> int:
        return ((len(self.tokens) - 1) // context) // batch

    def sequential_batch(self, k: int, batch: int, context: int, device=None) -> Tuple[Tensor, Tensor]:
        if not 0 <= k < self.num_sequential_batches(batch, context):
            raise IndexError("sequential batch index out of range")
        return self._make([(k * batch + b) * context for b in range(batch)], context, device)


__all__ = ["Dataset", "TensorDataset", "DataLoader", "TokenDataset"]
