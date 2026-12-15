"""Events as SSD inputs and targets.

Item: x (C, 340, 360) float32 and jets (MAX_JETS, 4) [class, u, v, pT target] padded with -1 rows (class 0 is
background, so jets are 1 = top, 2 = W/Z, 3 = H). No padding of the image: PF-Jet-SSD works on the raw grid.

* `top_w`: "keep" keeps the W labels that sit inside top jets as W/Z jets, as PF-Jet-SSD does (its Table 1 counts
  them); "drop" removes them (render.kept_label_rows).
* `norm`: "event_std" (PF-Jet-SSD: the whole C x 340 x 360 image standardised with its own mean and std),
  "channel_max" (each channel divided by a fixed scale, e.g. its maximum over the training set; for quantization),
  or "log1p" (log(1 + x) per cell, a fixed scaling that suits fixed-point inputs).
* `pt_scale`: "event_max" (PF-Jet-SSD: jet pT divided by the event's largest cell value) or a constant in GeV.
* augmentation: eta and phi flips with probability 0.5 each, deterministic per (seed, epoch, copy, event).
* `repeat`: passes over the events per epoch. PF-Jet-SSD trained on the three identical training files, so one of
  its epochs is 3 passes over the 30k unique events; repeat = 3 keeps its epoch and schedule.
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from pfjetlite.data.render import eta_flip, kept_label_rows, phi_flip, render_core
from pfjetlite.data.splits import SplitDataset, split_parts
from pfjetlite.data.store import EventStore

from .boxes import to_uv

MAX_JETS = 4
NORMS = ("event_std", "channel_max", "log1p")


def normalise(core: np.ndarray, norm: str, scale=None) -> np.ndarray:
    if norm == "event_std":
        m, s = core.mean(), core.std(ddof=1)  # torch.std is unbiased, as in PF-Jet-SSD's generator
        return (core - m) / (s if s > 0 else 1.0)
    if norm == "channel_max":
        return core / np.asarray(scale, np.float32)[:, None, None]
    if norm == "log1p":
        return np.log1p(np.maximum(core, 0.0))
    raise ValueError(f"norm must be one of {NORMS}")


def jet_targets(labels: np.ndarray, top_w: str, pt_scale, core: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels, np.float32).reshape(-1, 4)
    if top_w == "drop":
        lab = kept_label_rows(lab)
    elif top_w != "keep":
        raise ValueError("top_w must be keep or drop")
    out = np.full((MAX_JETS, 4), -1.0, np.float32)
    if len(lab) > MAX_JETS:
        raise ValueError(f"{len(lab)} jets > MAX_JETS={MAX_JETS}")
    u, v = to_uv(lab[:, 1], lab[:, 2])
    denom = float(core.max()) if pt_scale == "event_max" else float(pt_scale)
    out[: len(lab)] = np.stack([lab[:, 0] + 1, u, v, lab[:, 3] / (denom if denom > 0 else 1.0)], 1)
    return out


class SSDDataset(torch.utils.data.Dataset):
    def __init__(self, store: EventStore, indices: np.ndarray, norm: str = "event_std", scale=None,
                 top_w: str = "keep", pt_scale="event_max", augment: bool = False, seed: int = 0, repeat: int = 1):
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}")
        if norm == "channel_max" and (scale is None or len(scale) != len(store.channels)):
            raise ValueError("norm channel_max needs one scale per channel")
        self.store, self.indices = store, np.asarray(indices, np.int64)
        self.norm, self.scale, self.top_w, self.pt_scale = norm, scale, top_w, pt_scale
        self.augment, self.seed, self.repeat = augment, int(seed), int(repeat)
        if self.repeat < 1:
            raise ValueError("repeat must be >= 1")
        self._epoch = mp.RawValue("q", 0)  # shared, so persistent DataLoader workers see set_epoch()

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self.indices) * self.repeat

    def event(self, k: int):
        copy, i = divmod(int(k), len(self.indices))
        i = int(self.indices[i])
        ev = self.store.event(i)
        if self.augment:
            rng = np.random.default_rng([self.seed, int(self._epoch.value), copy, i])
            if rng.random() < 0.5:
                ev = eta_flip(ev)
            if rng.random() < 0.5:
                ev = phi_flip(ev)
        return ev

    def __getitem__(self, k: int):
        ev = self.event(k)
        core = render_core(ev, self.store.channels)
        jets = jet_targets(ev.labels, self.top_w, self.pt_scale, core)
        return torch.from_numpy(normalise(core, self.norm, self.scale).astype(np.float32)), torch.from_numpy(jets)


def make_ssd_dataset(root: str | Path, scheme: str, split: str, channels, limit: int | None = None, seed: int = 0,
                     **kw) -> SplitDataset:
    """The de-duplicated parts of a split (splits.split_parts) as SSD items; `limit` keeps a seeded random subset
    per part (never the first n: the files are ordered by process)."""
    parts_all = split_parts(root, scheme, split, channels)
    total = sum(len(i) for _, i in parts_all)
    parts = []
    for k, (store, idx) in enumerate(parts_all):
        if limit is not None:
            n = max(1, int(round(limit * len(idx) / total)))
            idx = np.sort(np.random.default_rng([seed, k]).choice(idx, size=min(n, len(idx)), replace=False))
        parts.append(SSDDataset(store, idx, seed=seed, **kw))
    return SplitDataset(parts)


def channel_maxima(root: str | Path, scheme: str, channels, limit: int | None = None) -> list[float]:
    """Largest cell value per channel over the training split (for norm channel_max)."""
    ds = make_ssd_dataset(root, scheme, "train", channels, limit=limit, norm="log1p")
    out = np.zeros(len(channels))
    for part in ds.datasets:
        for i in part.indices:
            out = np.maximum(out, render_core(part.store.event(int(i)), part.store.channels).reshape(len(channels), -1).max(1))
    return out.tolist()


