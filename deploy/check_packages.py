#!/usr/bin/env python3
"""Load every network in this folder with the code in ./code and check it reproduces its reference outputs.

    python check_packages.py

Needs PyTorch and the patched PQuantML (README.md, Setup and check). Exits 1 if any network differs.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code" / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import pfjetlite  # noqa: E402
from pfjetlite.ssd.train import load_ssd_checkpoint  # noqa: E402

print(f"pfjetlite from {Path(pfjetlite.__file__).parent}")
bad = 0
for pkg in sorted(p.parent for p in HERE.glob("*/model_final.pt")):
    model, cfg = load_ssd_checkpoint(pkg / "model_final.pt", torch.device("cpu"))
    ref = np.load(pkg / "reference.npz")
    with torch.no_grad():
        out = dict(zip(("loc", "cls", "reg"), model.eval()(torch.from_numpy(ref["x"]), with_aux=False)))
    diff = max(float(np.abs(out[k].numpy() - ref[k]).max()) for k in out)
    n_diff = sum(int((out[k].numpy() != ref[k]).sum()) for k in out)
    n_all = sum(ref[k].size for k in out)
    bad += n_diff > 0
    print(f"{pkg.name}: " + ("identical" if not n_diff else f"DIFFERS in {n_diff} of {n_all} values")
          + f" on {ref['x'].shape[0]} reference images (max |diff| {diff:.3g})")
sys.exit(1 if bad else 0)
