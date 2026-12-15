#!/usr/bin/env python3
"""The channel export of a pruned SSD run (pfjetlite.ssd.channels): <run>/checkpoints/<ckpt>.pt ->
<ckpt>-small.pt, the same compressed network without its dead channels (same outputs, fewer parameters and BOPs).
A pruned run writes checkpoints/final-small.pt itself when it finishes; this script is for older checkpoints.

    KERAS_BACKEND=torch python scripts/export_channels.py runs/ssd-p-q8-pdp30              # final.pt
    KERAS_BACKEND=torch python scripts/export_channels.py runs/ssd-p-q8-pdp30 --checkpoint best

Then `scripts/evaluate.py <run> --checkpoint final-small` scores it."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfjetlite.ssd.channels import export_small_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--checkpoint", default="final")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    src = a.run / "checkpoints" / f"{a.checkpoint}.pt"
    dst = src.with_name(f"{a.checkpoint}-small.pt")
    rep = export_small_checkpoint(src, dst, a.device)
    print(json.dumps({"widths_before": rep["widths_before"], "widths": rep["widths"], "removed": rep["removed"]}))
    for k in ("params", "macs", "bops", "ebops"):
        print(f"{k:7s} {rep['cost_before'][k]:>14,.0f} -> {rep['cost'][k]:>14,.0f}")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
