"""Detector geometry and label conventions for the Jet-SSD calorimeter images.

Every number here is derived, not guessed:

* eta grid: the Delphes CMS Phase-2 card used by Jet-SSD (CMS_PhaseII_50PU_CEVA.tcl) puts ECAL tower edges at
  -2.958 + k * 0.0174 (endcap and barrel lists both land on this lattice), and Jet-SSD keeps the edges strictly
  inside (-3, 3). That gives exactly 340 uniform bins of 0.0174 over (-2.958, 2.958).
* phi grid: 360 bins of pi/180 starting at -pi.
* class ids in the HDF5 `labels` field: t = 0, V (W/Z) = 1, H = 2 (Jet-SSD `PhysicsConstants.settings`).

Pinned by tests/test_geometry.py.
"""
from __future__ import annotations

import math

# ---- raw grid (Jet-SSD) -------------------------------------------------------------------------------------------
N_ETA = 340
N_PHI = 360
ETA_MIN = -2.958
D_ETA = 0.0174
PHI_MIN = -math.pi
D_PHI = math.pi / 180.0

# ---- channels ------------------------------------------------------------------------------------------------------
# Delphes energy-flow collections. EFlowPhoton ~ ECAL towers and EFlowNeutralHadron ~ HCAL towers *after* the
# track-matched energy has been removed; EFlowTrack carries the charged component (pT). DEFAULT_CHANNELS is only the
# default of the store and render helpers; an SSD run reads the channels of its config (all three by default).
CHANNELS_ALL = ("EFlowTrack", "EFlowPhoton", "EFlowNeutralHadron")
CHANNEL_VALUE_FIELD = {"EFlowTrack": "PT", "EFlowPhoton": "ET", "EFlowNeutralHadron": "ET"}
DEFAULT_CHANNELS = ("EFlowPhoton", "EFlowNeutralHadron")

# ---- labels --------------------------------------------------------------------------------------------------------
RAW_T, RAW_V, RAW_H = 0, 1, 2  # ids stored in the HDF5. W and Z share one id: the files cannot tell them apart.

# Class scheme: model class names (index 0 = background) and the raw id -> class map. top_v_h: the three jet labels the
# dataset provides, as in PFJet-SSD (arXiv:2202.04499): top, W/Z, Higgs (4 outputs with the background).
CLASS_SCHEMES = {
    "top_v_h": (("bg", "top", "V", "H"), {RAW_T: 1, RAW_V: 2, RAW_H: 3}),
}
DEFAULT_CLASSES = "top_v_h"


def class_names(scheme: str = DEFAULT_CLASSES) -> tuple[str, ...]:
    if scheme not in CLASS_SCHEMES:
        raise ValueError(f"class scheme must be one of {sorted(CLASS_SCHEMES)}, got {scheme!r}")
    return CLASS_SCHEMES[scheme][0]


# ---- splits (Zenodo record 4883651) --------------------------------------------------------------------------------
# File sizes and event counts match Jet-SSD's ssd-config.yml sizes (30000 x 3, 12000 x 3, 90000). These are *stored*
# events: SSD_0-2 are three copies of the same 30k events and SSD_3-5 three copies of the same 12k. Never train on the stores directly; use `splits.split_parts`, which de-duplicates.
SPLIT_FILES = {
    "train": ("SSD_0.h5", "SSD_1.h5", "SSD_2.h5"),
    "val": ("SSD_3.h5", "SSD_4.h5", "SSD_5.h5"),
    "test": ("SSD_6.h5",),
}
SPLIT_SIZES = {"train": 90_000, "val": 36_000, "test": 90_000}


def eta_center(k):
    """Centre of eta bin k (works on numpy arrays)."""
    return ETA_MIN + (k + 0.5) * D_ETA


def phi_center(j):
    """Centre of phi bin j (works on numpy arrays)."""
    return PHI_MIN + (j + 0.5) * D_PHI


def radius_in_pixels(r: float) -> tuple[float, float]:
    """(eta, phi) half-extent in pixels of a disc of radius r in (eta, phi)."""
    return r / D_ETA, r / D_PHI
