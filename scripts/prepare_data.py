#!/usr/bin/env python3
"""Re-encode the raw Jet-SSD HDF5 files as memory-mappable CSR arrays.

    python scripts/prepare_data.py                     # all splits -> data/processed/jet_ssd_v1/
    python scripts/prepare_data.py --splits val        # one split

Run scripts/download_data.py first. Lossless: tests/test_data.py compares events against the HDF5.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfjetlite.data.prepare import convert_split  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "jet_ssd")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "jet_ssd_v1")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--skip-md5", action="store_true")
    a = ap.parse_args()
    for split in a.splits:
        t0 = time.time()
        meta = convert_split(a.raw, a.out, split, check_md5=not a.skip_md5)
        print(f"{split}: {meta['n_events']} events, entries {meta['entries']}  ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
