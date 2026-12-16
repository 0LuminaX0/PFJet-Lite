"""Train / val / test definitions over the prepared stores.

Why this module exists: the Zenodo files are NOT 90k / 36k / 90k unique events. Jet-SSD's hdf5-generator-mix.py
(lines 21-53) fills every output file of a split from the same source range `[:limit]`, so SSD_0 == SSD_1 == SSD_2 and
SSD_3 == SSD_4 == SSD_5 event-for-event (only the HDF5 container bytes, hence the MD5s, differ). Unique events:
train 30k, val 12k, test 90k; the three splits are mutually disjoint (verified by hashing every event).
Pinned by tests/test_splits.py.

Schemes
-------
resplit  more training data: train = SSD_0 + 2/3 of SSD_6 (30k + 60k), val = SSD_3 (12k), test = the other 1/3 of
         SSD_6 (30k). SSD_6 is stored in per-process blocks, so the cut is stratified by process (tt / VV / HH / none)
         with a fixed seed.
dedup    (the SSD default) the Zenodo roles with the copies removed: train = SSD_0 (30k), val = SSD_3 (12k), test = SSD_6 (90k).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import geometry as G
from .store import EventStore

SCHEMES = ("dedup", "resplit")
RESPLIT_SEED = 20261122
RESPLIT_TRAIN_FRACTION = 2 / 3


def _first_copy(store: EventStore) -> np.ndarray:
    src = np.load(store.dir / "source.npy", mmap_mode="r")
    return np.flatnonzero(np.asarray(src[:, 0]) == 0)


def process_tags(store: EventStore) -> np.ndarray:
    """0 = tt, 1 = VV, 2 = HH, 3 = no label, per event (processes never mix within an event)."""
    lp = np.load(store.dir / "labels_ptr.npy")
    ids = np.load(store.dir / "labels.npy")[:, 0].astype(np.int64)
    ev = np.repeat(np.arange(len(lp) - 1), np.diff(lp))
    has = np.zeros((len(lp) - 1, 3), bool)
    has[ev, ids] = True
    return np.where(has[:, G.RAW_T], 0, np.where(has[:, G.RAW_H], 2, np.where(has[:, G.RAW_V], 1, 3)))


def _resplit_test_store(store: EventStore) -> tuple[np.ndarray, np.ndarray]:
    tags = process_tags(store)
    rng = np.random.default_rng(RESPLIT_SEED)
    train, test = [], []
    for t in np.unique(tags):
        idx = rng.permutation(np.flatnonzero(tags == t))
        k = int(round(len(idx) * RESPLIT_TRAIN_FRACTION))
        train.append(idx[:k])
        test.append(idx[k:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def split_parts(root: str | Path, scheme: str, split: str, channels=G.DEFAULT_CHANNELS) -> list[tuple[EventStore, np.ndarray]]:
    """[(store, event indices), ...] making up `split` under `scheme`."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    st = {s: EventStore(root, s, channels) for s in ("train", "val", "test")}
    if split == "val":
        return [(st["val"], _first_copy(st["val"]))]
    if scheme == "dedup":
        if split == "train":
            return [(st["train"], _first_copy(st["train"]))]
        return [(st["test"], np.arange(len(st["test"])))]
    tr, te = _resplit_test_store(st["test"])
    if split == "train":
        return [(st["train"], _first_copy(st["train"])), (st["test"], tr)]
    return [(st["test"], te)]


class SplitDataset(torch.utils.data.ConcatDataset):
    """Concatenation of dataset parts (one per store) that forwards `set_epoch` to every part."""

    def set_epoch(self, epoch: int) -> None:
        for d in self.datasets:
            d.set_epoch(epoch)
