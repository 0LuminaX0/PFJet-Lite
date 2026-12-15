"""Package a finished SSD run for sharing (checkpoints/), and load such a package back.

A run folder holds what the training wrote, including
machine-specific details (the absolute data path, the host, the code bundle) and every epoch's checkpoint with its
optimizer state. `export_ssd_run` keeps what a reader needs to load, run and evaluate the model:

    checkpoints/<run>/
      model.pt          one checkpoint's weights + the config + its val record + code commit (only with weights)
      config.yaml       the training config, data.root set to the repository's default
      metrics.jsonl     one record per epoch (as written by the loop)
      summary.json
      provenance.json   code commit, library versions, GPU type, data source MD5s, start time, model size
      plots/results.png (redraw every chart with pfjetlite.ssd.plots.plot_ssd_run)

`model.pt` has the keys of a training checkpoint (`model`, `config`, `epoch`, `val`, and `pq_stage` for a compressed
run), so `pfjetlite.ssd.train.load_ssd_checkpoint` and scripts/evaluate.py read it as they read a run's checkpoint. It
also names the checkpoint it came from (`checkpoint`, e.g. `last-bn` for one with recalibrated BN statistics,
scripts/recalibrate_bn.py) and, when scripts/evaluate.py scored that checkpoint on val, its standard val mAP
(`val_map_std`). It holds only tensors and plain values, so `torch.load(..., weights_only=True)` reads it safely. A
compressed run needs PQuantML and KERAS_BACKEND=torch to load.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path, PureWindowsPath

import torch
import yaml

from .config import SSDConfig

PLOTS = ("results.png",)
PROVENANCE_KEYS = ("python", "torch", "cuda", "device", "data_source_md5", "started", "model")
CHECKPOINT_KEYS = ("epoch", "val", "pq_stage", "bn_recal")
STANDARD_KEY = "once+recall+area"


def _public_config(cfg: dict) -> dict:
    cfg = json.loads(json.dumps(cfg))  # deep copy
    cfg["data"]["root"] = SSDConfig().data.root
    return cfg


def _public_provenance(prov: dict, commit: str) -> dict:
    """The shareable keys; the start checkpoint as <run>/checkpoints/<file>, without the path to the runs folder."""
    public = {"commit": commit, **{k: prov[k] for k in PROVENANCE_KEYS if k in prov}}
    if (public.get("model") or {}).get("init"):
        init = "/".join(PureWindowsPath(public["model"]["init"]).parts[-3:])  # reads both path styles
        public["model"] = {**public["model"], "init": init}
    return public


def _plain(x):
    """Plain Python values for torch.load(weights_only=True): the loop's records hold numpy scalars."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x.item() if hasattr(x, "item") and not isinstance(x, torch.Tensor) else x


def _val_eval(run_dir: Path, checkpoint: str, score: str) -> float | None:
    """Standard val mAP of `checkpoint` from <run>/eval/<checkpoint>-val.json (scripts/evaluate.py), if scored."""
    path = run_dir / "eval" / f"{checkpoint}-val.json"
    if not path.is_file():
        return None
    ev = json.loads(path.read_text())
    return float(ev["scores"][score]["ap"][STANDARD_KEY]["map"])


def export_ssd_run(run_dir: str | Path, out_dir: str | Path, commit: str, checkpoint: str | None = "best") -> Path:
    """Write the shareable part of `run_dir` to `out_dir`; `checkpoint` (best, last-bn, ...) becomes model.pt, None
    exports metrics only. `commit` is the repository commit whose code the run used."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    if not summary.get("complete"):
        raise ValueError(f"{run_dir} has not finished; export only complete runs")
    cfg = _public_config(yaml.safe_load((run_dir / "config.yaml").read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    shutil.copyfile(run_dir / "metrics.jsonl", out_dir / "metrics.jsonl")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    prov = json.loads((run_dir / "provenance.json").read_text())
    (out_dir / "provenance.json").write_text(json.dumps(_public_provenance(prov, commit), indent=2))
    for name in PLOTS:
        if (run_dir / "plots" / name).is_file():
            (out_dir / "plots").mkdir(exist_ok=True)
            shutil.copyfile(run_dir / "plots" / name, out_dir / "plots" / name)
    if checkpoint is not None:
        ck = torch.load(run_dir / "checkpoints" / f"{checkpoint}.pt", map_location="cpu", weights_only=False)
        state = {k: v.detach().contiguous() for k, v in ck["model"].items()}
        pkg = {"model": state, "config": _public_config(ck["config"]), "commit": commit, "checkpoint": checkpoint,
               **{k: _plain(ck[k]) for k in CHECKPOINT_KEYS if k in ck}}
        val = _val_eval(run_dir, checkpoint, cfg.get("detect", {}).get("score", "softmax"))
        if val is not None:
            pkg["val_map_std"] = val
        torch.save(pkg, out_dir / "model.pt")
    return out_dir


def load_exported_ssd(path: str | Path, device: str = "cpu"):
    """(model in eval mode, its SSDConfig, the package's extra fields) from a model.pt or its folder."""
    from .train import load_ssd_checkpoint

    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    pkg = torch.load(path, map_location=device, weights_only=True)
    model, cfg = load_ssd_checkpoint(path, torch.device(device))
    info = {k: pkg[k] for k in ("epoch", "val", "commit", "checkpoint", "val_map_std", "bn_recal") if k in pkg}
    return model.eval(), cfg, info
