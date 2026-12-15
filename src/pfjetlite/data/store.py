"""Memory-mapped access to the CSR arrays written by `prepare.py`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import geometry as G
from .prepare import FORMAT_VERSION
from .render import SparseEvent


class EventStore:
    """Random access to prepared events. Arrays are memory-mapped, so DataLoader workers share the OS page cache."""

    def __init__(self, root: str | Path, split: str, channels=G.DEFAULT_CHANNELS):
        self.dir = Path(root) / split
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing: run `python scripts/prepare_data.py` first")
        self.meta = json.loads(meta_path.read_text())
        if self.meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"{self.dir}: format {self.meta['format_version']} != {FORMAT_VERSION}; re-run prepare")
        unknown = set(channels) - set(self.meta["channels"])
        if unknown:
            raise ValueError(f"unknown channels {sorted(unknown)}")
        self.split = split
        self.channels = tuple(channels)
        self._arrays: dict[str, np.ndarray] | None = None

    def _load(self) -> dict[str, np.ndarray]:
        if self._arrays is None:  # lazily, so a pickled store re-opens its maps inside each worker
            a = {}
            for ch in self.channels:
                for k in ("ptr", "eta", "phi", "val"):
                    a[f"{ch}_{k}"] = np.load(self.dir / f"{ch}_{k}.npy", mmap_mode="r")
            a["labels_ptr"] = np.load(self.dir / "labels_ptr.npy", mmap_mode="r")
            a["labels"] = np.load(self.dir / "labels.npy", mmap_mode="r")
            a["source"] = np.load(self.dir / "source.npy", mmap_mode="r")
            self._arrays = a
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __len__(self) -> int:
        return int(self.meta["n_events"])

    def event(self, i: int) -> SparseEvent:
        a = self._load()
        if not 0 <= i < len(self):
            raise IndexError(i)
        chans = {}
        for ch in self.channels:
            lo, hi = a[f"{ch}_ptr"][i], a[f"{ch}_ptr"][i + 1]
            chans[ch] = (
                np.asarray(a[f"{ch}_eta"][lo:hi]),
                np.asarray(a[f"{ch}_phi"][lo:hi]),
                np.asarray(a[f"{ch}_val"][lo:hi]),
            )
        lo, hi = a["labels_ptr"][i], a["labels_ptr"][i + 1]
        return SparseEvent(chans, np.array(a["labels"][lo:hi], dtype=np.float32))

    def files(self) -> list[Path]:
        """The array files this store reads (selected channels only)."""
        names = [f"{ch}_{k}.npy" for ch in self.channels for k in ("ptr", "eta", "phi", "val")]
        return [self.dir / n for n in names + ["labels_ptr.npy", "labels.npy", "source.npy"]]

    def warm_cache(self, chunk: int = 1 << 24) -> int:
        """Read every file once, sequentially, so later random access is served from the OS page cache (shared by
        all DataLoader workers). On a 5400 rpm disk, random memory-mapped reads gave ~50 events/s; after this
        warm-up, 8 workers delivered ~580 events/s. Returns the number of bytes read."""
        total = 0
        for path in self.files():
            with path.open("rb") as fh:
                while block := fh.read(chunk):
                    total += len(block)
        return total

    def source(self, i: int) -> tuple[int, int]:
        """(file index in the split, event index in that HDF5 file): provenance for any event."""
        f, e = self._load()["source"][i]
        return int(f), int(e)
