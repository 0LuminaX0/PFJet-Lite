#!/usr/bin/env python3
"""Copy the shareable part of a finished SSD run into checkpoints/ (see pfjetlite.ssd.export).

    python scripts/export_run.py runs/ssd-p-hw-x050 --to checkpoints/ssd-p-hw-x050 --commit <git commit>
    python scripts/export_run.py runs/ssd-p-hw-x050 --to checkpoints/ssd-p-hw-x050 --commit <git commit> --no-weights

--commit is the repository commit whose code trained the run. The checkpoint named by --checkpoint (default best;
final for a compressed run's checkpoint after final compression) is exported as model.pt.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pfjetlite.ssd.export import export_ssd_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--to", type=Path, required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--no-weights", action="store_true", help="metrics, config and charts only")
    ap.add_argument("--checkpoint", default="best", help="the checkpoint to export (best, final, last-bn, ...)")
    a = ap.parse_args()
    out = export_ssd_run(a.run, a.to, a.commit, checkpoint=None if a.no_weights else a.checkpoint)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{a.run} -> {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
