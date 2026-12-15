#!/usr/bin/env python3
"""Compare runs with reference runs by a noise rule (|difference| < 0.005 mAP: no measurable effect).

    python scripts/compare_runs.py checkpoints/ssd-p-hw-eca checkpoints/ssd-p-hw-x050 \
        --ref checkpoints/ssd-p-baseline-s*
    python scripts/compare_runs.py runs/ssd-p-hw-x050 --ref runs/ssd-p-hw-eca* --split test   # from eval/best-test.json
    python scripts/compare_runs.py runs/ssd-p-hw-x050 --ref checkpoints/ssd-p-baseline-s* --json out.json

Val (the default) reads each run's best epoch by the standard val mAP from metrics.jsonl, which is how `best.pt` is
chosen. `--split test` reads the evaluation written by scripts/evaluate.py; the test split is for final results only.
`--checkpoint` reads that evaluation for any split, e.g. `--split val --checkpoint last-bn` for runs whose stored BN
statistics are off (scripts/recalibrate_bn.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfjetlite.ssd.compare import CLASSES, NOISE_MAP, compare, eval_score, val_score  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="candidate run directories")
    ap.add_argument("--ref", nargs="+", type=Path, required=True, help="reference run directories (e.g. 3 seeds)")
    ap.add_argument("--split", default="val", help="val (metrics.jsonl) or the split of eval/best-<split>.json")
    ap.add_argument("--checkpoint", default=None, help="score <run>/eval/<checkpoint>-<split>.json (default: best "
                    "for test; metrics.jsonl for val)")
    ap.add_argument("--threshold", type=float, default=NOISE_MAP, help="noise band in mAP (default 0.005)")
    ap.add_argument("--json", type=Path, default=None, help="also write the comparison as JSON")
    a = ap.parse_args()
    if a.split == "val" and a.checkpoint is None:
        score = val_score
    else:
        score = lambda r: eval_score(r, a.split, a.checkpoint or "best")  # noqa: E731
    out = compare([score(r) for r in a.runs], [score(r) for r in a.ref], a.threshold)
    ref = out["reference"]
    print(f"reference ({ref['n']} runs, {a.split}): mAP {ref['map_mean']:.4f} +- {ref['map_std']:.4f}; "
          f"noise band +-{a.threshold}")
    print(f"{'run':28s} {'epoch':>5s} {'mAP':>7s} {'diff':>8s}  " + "  ".join(f"d_{c:>4s}" for c in CLASSES) + "  verdict")
    for r in out["candidates"]:
        print(f"{r['run']:28s} {r['epoch']:5d} {r['map']:7.4f} {r['delta']:+8.4f}  "
              + "  ".join(f"{r['delta_ap'][c]:+6.4f}" for c in CLASSES) + f"  {r['verdict']}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
