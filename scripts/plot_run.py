#!/usr/bin/env python3
"""Render the training curves of SSD runs into <run>/plots/ (one PNG per curve, plus results.png).

    python scripts/plot_run.py runs/ssd-p-baseline
    python scripts/plot_run.py checkpoints/*

Training does this by itself after every epoch; use this for shipped checkpoints or runs copied from elsewhere.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfjetlite.ssd.plots import plot_ssd_run  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+", type=Path, help="run directories (each with a metrics.jsonl)")
args = ap.parse_args()
for run in args.runs:
    if not run.is_dir():
        continue
    files = plot_ssd_run(run)
    print(f"{run}: {len(files)} charts -> {run / 'plots'}" if files else f"{run}: no metrics.jsonl, skipped")
