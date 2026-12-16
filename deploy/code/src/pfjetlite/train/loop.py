"""Reproducibility helpers shared by the training loop: the repository root, seeding, and run provenance."""
from __future__ import annotations

import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


# ---- reproducibility / provenance ------------------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _git(path: Path) -> dict:
    def q(*args):
        try:
            return subprocess.run(["git", *args], cwd=path, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # pragma: no cover
            return None

    return {"commit": q("rev-parse", "HEAD"), "dirty": bool(q("status", "--porcelain")), "branch": q("rev-parse", "--abbrev-ref", "HEAD")}


def provenance(cfg) -> dict:
    data_root = Path(cfg.data.root)
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    metas = {}
    for s in ("train", "val", "test"):
        p = data_root / s / "meta.json"
        if p.exists():
            metas[s] = [x["md5"] for x in json.loads(p.read_text())["sources"]]
    return {
        "repo": _git(ROOT),
        "pquantml": _git(ROOT / "third_party" / "PQuantML"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "data_source_md5": metas,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
