#!/usr/bin/env python3
"""Recalibrate the BN statistics of float SSD checkpoints (pfjetlite.ssd.bn): checkpoints/<name>.pt -> <name>-bn.pt.

    python scripts/recalibrate_bn.py runs/ssd-p-baseline --checkpoint last
    python scripts/evaluate.py runs/ssd-p-baseline --checkpoint last-bn --split val --score softmax

For runs trained with `run.bn_recal_events: 0` (configs/ssd-p-baseline.yaml), whose stored statistics come from
training with DropBlock on.
The events are those the training loop uses (pfjetlite.ssd.train.bn_recal_loader: the first run.bn_recal_events of the
run's seeded training subset, no augmentation), so a recalibrated checkpoint is what the loop would have stored. The
copy keeps everything else (weights, config, epoch, the stored val record of the old statistics) and adds `bn_recal`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from pfjetlite.ssd.bn import recalibrate_bn  # noqa: E402
from pfjetlite.ssd.train import autocast, bn_recal_loader, load_ssd_checkpoint  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--checkpoint", default="last", help="best, last, or a file stem in checkpoints/")
    ap.add_argument("--events", type=int, default=None, help="default: the run's run.bn_recal_events (10,000)")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "processed" / "jet_ssd_v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    for run in a.runs:
        src = run / "checkpoints" / f"{a.checkpoint}.pt"
        model, cfg = load_ssd_checkpoint(src, device)
        if cfg.compress.enabled:
            raise SystemExit(f"{src}: compressed; recalibrate its float init instead")
        cfg.data.root, cfg.data.workers = str(a.data_root), a.workers
        if a.events is not None:
            cfg.run.bn_recal_events = a.events
        n = recalibrate_bn(model, bn_recal_loader(cfg, device), device, lambda: autocast(cfg, device))
        ck = torch.load(src, map_location="cpu", weights_only=False)
        ck = {k: v for k, v in ck.items() if k not in ("optimizer", "scheduler", "scaler", "history", "rng")}
        ck["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
        ck["bn_recal"] = {"from": src.name, "events": n}
        out = src.with_name(f"{a.checkpoint}-bn.pt")
        torch.save(ck, out)
        print(f"{run.name}: {src.name} (epoch {ck.get('epoch')}) -> {out.name}, BN statistics from {n} training events")
    return 0


if __name__ == "__main__":
    sys.exit(main())
