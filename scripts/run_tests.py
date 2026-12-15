#!/usr/bin/env python3
"""Run the test suite in one pytest session with the torch backend of Keras (PQuantML fixes its backend at import).

    python scripts/run_tests.py                    # every test; data tests need data/processed/jet_ssd_v1
    python scripts/run_tests.py --fast             # skip tests marked slow
    python scripts/run_tests.py --data <folder>    # data stored elsewhere: the folder that holds processed/jet_ssd_v1
    python scripts/run_tests.py -- -k ssd_pq -x    # anything after -- goes to pytest

Tests marked `data` skip without the prepared data, `pquant` ones without PQuantML (scripts/setup_pquantml.py), and
GPU-only checks without a CUDA device.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="deselect tests marked slow")
    ap.add_argument("--data", type=Path, default=None, help="folder holding processed/jet_ssd_v1 (and raw/jet_ssd)")
    ap.add_argument("pytest_args", nargs="*", help="extra pytest arguments (after --)")
    a = ap.parse_args()
    env = dict(os.environ, KERAS_BACKEND="torch", PYTHONPATH=os.pathsep.join(
        [str(ROOT / "src"), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]))
    if a.data is not None:
        env["PFJETLITE_DATA"] = str(a.data.resolve())
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests",
           *(["-m", "not slow"] if a.fast else []), *a.pytest_args]
    print(f"$ KERAS_BACKEND=torch {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
