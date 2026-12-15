"""Shared fixtures.

The Keras backend is fixed per process by KERAS_BACKEND (PQuantML reads it at import time too); the suite runs with
the torch backend. The prepared data are looked up in data/ or in $PFJETLITE_DATA (the folder that holds
processed/jet_ssd_v1 and raw/jet_ssd); tests that need them are skipped otherwise.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

try:  # exact fp32 everywhere: cuDNN's default TF32 convolutions drift enough to make every equality test
    import torch  # meaningless on GPU

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]

import pfjetlite  # noqa: E402

# the package under test is this repository's src/, never another installed copy
assert Path(pfjetlite.__file__).resolve().is_relative_to(ROOT / "src"), pfjetlite.__file__
DATA_DIR = Path(os.environ.get("PFJETLITE_DATA", ROOT / "data"))  # override to test against data stored elsewhere
RAW_DIR = DATA_DIR / "raw" / "jet_ssd"
PROCESSED_DIR = DATA_DIR / "processed" / "jet_ssd_v1"


@pytest.fixture(scope="session")
def processed_dir() -> Path:
    if not (PROCESSED_DIR / "val" / "meta.json").exists():
        pytest.skip("prepared data missing: run scripts/download_data.py and scripts/prepare_data.py")
    return PROCESSED_DIR


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    if not (RAW_DIR / "SSD_3.h5").exists():
        pytest.skip("raw data missing: run scripts/download_data.py")
    return RAW_DIR


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def _fake_ssd_run(run_dir, cfg, model, checkpoint="best", extra=None, eval_map=None):
    """A finished run folder as the training loop leaves it on a cluster, with machine-specific details."""
    import json

    import torch
    import yaml

    run_dir = Path(run_dir)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "plots").mkdir()
    raw = cfg.to_dict()
    raw["data"]["root"] = "/cluster/someone/project/data/processed/jet_ssd_v1"
    (run_dir / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    (run_dir / "metrics.jsonl").write_text(json.dumps({"epoch": 0, "val_map_std": 0.5}) + "\n")
    (run_dir / "summary.json").write_text(json.dumps({"complete": True, "best_val_map": 0.5}))
    (run_dir / "provenance.json").write_text(json.dumps({"torch": "x", "host": "node-17", "device": "GPU",
                                                         "model": {"inference_parameters": 1}}))
    (run_dir / "plots" / "results.png").write_bytes(b"png")
    (run_dir / "plots" / "loss.png").write_bytes(b"png")
    val = {"val_map_std": 0.5, "val_detections_per_event": np.float64(7.5)}  # the loop stores numpy scalars
    ck = {"model": model.state_dict(), "config": raw, "epoch": 3, "val": val, **(extra or {})}
    torch.save({**ck, "optimizer": {"state": {}}}, run_dir / "checkpoints" / f"{checkpoint}.pt")
    if eval_map is not None:
        (run_dir / "eval").mkdir()
        ap = {"once+recall+area": {"map": eval_map}}
        (run_dir / "eval" / f"{checkpoint}-val.json").write_text(json.dumps({"scores": {"softmax": {"ap": ap}}}))
    return run_dir


@pytest.fixture
def fake_ssd_run():
    """Builds a finished SSD run folder: fake_ssd_run(run_dir, cfg, model, checkpoint, extra, eval_map)."""
    return _fake_ssd_run
