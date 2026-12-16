#!/usr/bin/env python3
"""Write a trained SSD run's final compressed network for the hardware side (pfjetlite.ssd.deploy).

    KERAS_BACKEND=torch python scripts/compress_for_fpga.py checkpoints/ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale \\
        --out deploy/w4b1to4
    KERAS_BACKEND=torch python scripts/compress_for_fpga.py runs/ssd-p-hw-x035-q8-kd-j-fixed-pdp40 --checkpoint best \\
        --out deploy/x035-pdp40 --val-events 2000

The run is a run folder (checkpoints/<--checkpoint>.pt), an exported folder (model.pt) or a .pt file. The script
applies PQuantML's final compression if the checkpoint has not had it, removes the dead channels of a pruned run,
takes --events reference images from the data (--synthetic: random sparse images, when no data are at hand), and
writes model_final.pt, config.yaml, layers.json, weights.npz, reference.npz and a README into --out. With
--val-events N it also scores the checkpoint before and after on N val events: the two must agree.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from pfjetlite.ssd.config import pt_scale_value  # noqa: E402
from pfjetlite.ssd.deploy import checkpoint_of, final_model, write_package  # noqa: E402


def data_root(cfg, override: str | None) -> Path:
    root = Path(override or cfg.data.root)
    return root if root.is_absolute() else ROOT / root


def dataset(cfg, root: Path, split: str, n: int):
    from pfjetlite.ssd.data import make_ssd_dataset

    d = cfg.data
    return make_ssd_dataset(str(root), d.scheme, split, d.channels, n, 0, norm=d.norm, scale=d.scale, top_w=d.top_w,
                            pt_scale=pt_scale_value(cfg))


def synthetic_inputs(n: int, shape, seed: int = 0) -> torch.Tensor:
    """Sparse non-negative images (about 0.5 % of the cells hold energy, as in the data), scaled by log1p."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, *shape)
    hit = torch.rand(n, *shape, generator=g) < 0.005
    x[hit] = torch.log1p(torch.rand(int(hit.sum()), generator=g) * 50)
    return x


def score(model, cfg, root: Path, n: int, device) -> float:
    from pfjetlite.ssd.boxes import GRID_LEVELS, priors
    from pfjetlite.ssd.loss import MultiBoxLoss
    from pfjetlite.ssd.train import evaluate_ssd

    ds = dataset(cfg, root, "val", n)
    dl = torch.utils.data.DataLoader(ds, batch_size=50, shuffle=False)
    loss_fn = MultiBoxLoss(priors(GRID_LEVELS[:1]), cfg.model.n_classes).to(device)  # the scores need no loss
    return float(evaluate_ssd(model, dl, loss_fn, cfg, device)["ap_std"]["map"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best", help="in a run folder: best, last, final, final-small or a number")
    ap.add_argument("--events", type=int, default=16, help="reference images")
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-root", help="the prepared data (default: the config's data.root under the repository)")
    ap.add_argument("--synthetic", action="store_true", help="random sparse reference images instead of data")
    ap.add_argument("--val-events", type=int, default=0, help="score before and after on this many val events")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    path = checkpoint_of(a.run, a.checkpoint)
    model, cfg, notes = final_model(path, device)
    if a.synthetic:
        from pfjetlite.models.ssd_torch import INPUT_SHAPE

        x = synthetic_inputs(a.events, INPUT_SHAPE)
    else:
        ds = dataset(cfg, data_root(cfg, a.data_root), a.split, a.events)
        x = torch.stack([ds[i][0] for i in range(min(a.events, len(ds)))])
    extra = {}
    if a.val_events:
        from pfjetlite.ssd.train import load_ssd_checkpoint

        root = data_root(cfg, a.data_root)
        before_model, before_cfg = load_ssd_checkpoint(path, device)
        extra["val_check"] = {"events": a.val_events, "before": score(before_model, before_cfg, root, a.val_events, device),
                              "after": score(model, cfg, root, a.val_events, device)}
        print(f"val standard mAP on {a.val_events} events: checkpoint {extra['val_check']['before']:.4f}, "
              f"final network {extra['val_check']['after']:.4f}")
    summary = write_package(model, cfg, notes, x, a.out, extra)
    t = summary["total"]
    print(f"{path} -> {a.out}: {t['params']:,} parameters ({t['params_nonzero']:,} non-zero), BOPs {t['bops']:.3e}, "
          f"{notes['final_compression']}" + (f", widths {notes['channels']['widths']}" if "channels" in notes else ""))
    print(json.dumps(summary["reference"]))


if __name__ == "__main__":
    main()
