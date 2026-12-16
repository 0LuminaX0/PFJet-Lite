#!/usr/bin/env python3
"""Load a shipped model, apply PQuantML's final compression and run it on validation events (needs the data).

    python scripts/final_model_example.py checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-pdp50/model.pt
"""
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402
from pquant.core.torch.layers import apply_final_compression  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pfjetlite.ssd.config import pt_scale_value  # noqa: E402
from pfjetlite.ssd.data import make_ssd_dataset  # noqa: E402
from pfjetlite.ssd.train import load_ssd_checkpoint  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-pdp50/model.pt"

# 1. The model: the network is built from the config stored in the checkpoint, then its weights are loaded.
model, cfg = load_ssd_checkpoint(path, torch.device("cpu"))

# 2. Final compression: the weights become their deployed fixed-point values (the outputs do not change).
apply_final_compression(model)
model.eval()

# 3. The data loader: validation events, scaled as the model was trained (cfg.data).
d = cfg.data
root = d.root if os.path.isabs(d.root) else os.path.join(ROOT, d.root)  # data/processed/jet_ssd_v1 by default
val = make_ssd_dataset(root, d.scheme, "val", d.channels, norm=d.norm, scale=d.scale, top_w=d.top_w,
                       pt_scale=pt_scale_value(cfg))
x, jets = next(iter(DataLoader(val, batch_size=25)))
with torch.no_grad():
    loc, cls, reg = model(x, with_aux=False)  # per cell of the 44 x 46 grid: 2 offsets, 4 class scores, pT
print(f"{path}: input {tuple(x.shape)} -> loc {tuple(loc.shape)}, cls {tuple(cls.shape)}, reg {tuple(reg.shape)}")
