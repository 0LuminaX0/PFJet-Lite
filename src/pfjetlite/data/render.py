"""Sparse event -> dense energy maps and cleaned labels. Pure numpy, framework-agnostic (pinned by tests/test_render.py).

* render_core: (C, 340, 360) energy per cell in GeV, summed over duplicate entries.
* eta_flip / phi_flip: the detector's mirror symmetries, applied to the sparse event so inputs and labels move together.
* label cleaning: Jet-SSD stores the hard-process W bosons of t -> bW as separate V labels sitting inside the top
  jets (95.6 % within dR < 0.8 of a top in SSD_0, median dR 0.09). The sample is a mix of three disjoint processes
  (HH, VV, tt), so in any event that contains a top every V label is a top daughter (kept_label_rows drops them).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry as G


@dataclass(frozen=True)
class SparseEvent:
    """One event: per-channel (eta_idx, phi_idx, value) arrays plus raw label rows [raw_id, eta, phi, pt]."""

    channels: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    labels: np.ndarray  # (n, 4) float32


# ---- augmentation (applied to the sparse event, so inputs and labels move together) --------------------------------
def eta_flip(ev: SparseEvent) -> SparseEvent:
    """Mirror eta -> -eta. The Delphes card and pp collisions are eta-symmetric."""
    ch = {k: ((G.N_ETA - 1 - e.astype(np.int32)).astype(np.int16), p, v) for k, (e, p, v) in ev.channels.items()}
    lab = ev.labels.copy()
    lab[:, 1] = G.N_ETA - 1 - lab[:, 1]
    return SparseEvent(ch, lab)


def phi_flip(ev: SparseEvent) -> SparseEvent:
    """Mirror phi -> -phi (bin j -> 359 - j). The detector and the physics are symmetric under it (PFJet-SSD's
    augmentation flips eta and phi)."""
    ch = {k: (e, (G.N_PHI - 1 - p.astype(np.int32)).astype(np.int16), v) for k, (e, p, v) in ev.channels.items()}
    lab = ev.labels.copy()
    lab[:, 2] = G.N_PHI - 1 - lab[:, 2]
    return SparseEvent(ch, lab)


# ---- inputs --------------------------------------------------------------------------------------------------------
def render_core(ev: SparseEvent, channels=G.DEFAULT_CHANNELS) -> np.ndarray:
    """Energy maps on the raw 340x360 grid, summed per cell (duplicates add, as energy does). Linear GeV."""
    core = np.zeros((len(channels), G.N_ETA * G.N_PHI), np.float32)
    for c, name in enumerate(channels):
        eta, phi, val = ev.channels[name]
        flat = eta.astype(np.int64) * G.N_PHI + phi.astype(np.int64)
        core[c] = np.bincount(flat, weights=val, minlength=G.N_ETA * G.N_PHI).astype(np.float32)
    return core.reshape(len(channels), G.N_ETA, G.N_PHI)


# ---- labels --------------------------------------------------------------------------------------------------------
def kept_label_rows(labels: np.ndarray) -> np.ndarray:
    """The label rows kept as jets, still with raw ids (t / V / H): top-daughter W labels removed."""
    labels = np.asarray(labels, np.float32).reshape(-1, 4)
    raw = labels[:, 0].astype(np.int64)
    assert np.isin(raw, (G.RAW_T, G.RAW_V, G.RAW_H)).all(), f"unknown raw ids {np.unique(raw)}"
    keep = raw != G.RAW_V if np.any(raw == G.RAW_T) else np.ones(len(raw), bool)
    return labels[keep].copy()
