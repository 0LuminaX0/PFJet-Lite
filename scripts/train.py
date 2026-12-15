#!/usr/bin/env python3
"""Train the jet SSD from a YAML config (`task: ssd`), in float or compressed with PQuantML (`compress.enabled`).

    python scripts/train.py --config configs/ssd-p-baseline.yaml
    python scripts/train.py --config configs/ssd-p-baseline.yaml --resume    # continue runs/<name>/ after a stop
    python scripts/train.py --config configs/smoke.yaml run.device=cpu optim.epochs=1

Overrides are `section.key=value` (values parsed as YAML). Outputs in runs/<run.name>/: config.yaml, provenance.json,
metrics.jsonl, summary.json, plots/, checkpoints/{last,best}.pt (compressed runs also final.pt; pruned runs
final-small.pt).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")  # PQuantML runs on Keras with the torch backend; set before any import
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfjetlite.ssd.config import is_ssd_config, load_ssd_config  # noqa: E402
from pfjetlite.ssd.train import fit_ssd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/checkpoints/last.pt if present")
    ap.add_argument("--out", type=Path, default=None, help="run directory (default: <run.out_dir>/<run.name>)")
    ap.add_argument("--max-epochs-this-job", type=int, default=None,
                    help="stop after this many epochs (checkpointed); resubmit with --resume to continue")
    ap.add_argument("overrides", nargs="*", help="section.key=value, e.g. optim.lr=1e-3 run.seed=1")
    a = ap.parse_args()
    if not is_ssd_config(a.config):
        print(f"{a.config}: not an SSD config (needs `task: ssd`)", file=sys.stderr)
        return 2
    cfg = load_ssd_config(a.config, a.overrides)
    run_dir = a.out or (Path(cfg.run.out_dir) if Path(cfg.run.out_dir).is_absolute() else ROOT / cfg.run.out_dir) / cfg.run.name
    if run_dir.exists() and (run_dir / "metrics.jsonl").exists() and not a.resume:
        print(f"{run_dir} already has a run; pass --resume or choose another run.name", file=sys.stderr)
        return 2
    summary = fit_ssd(cfg, run_dir, resume=a.resume, log=lambda s: print(s, flush=True),
                      max_epochs_this_job=a.max_epochs_this_job)
    state = "complete" if summary["complete"] else "paused (resubmit with --resume)"
    print(f"{state}: best val mAP {summary['best_val_map']:.4f}  -> {run_dir}")
    return 0 if summary["complete"] else 3  # 3 = more epochs to go, so a job chain knows to resubmit


if __name__ == "__main__":
    sys.exit(main())
