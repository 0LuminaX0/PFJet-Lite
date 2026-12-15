#!/usr/bin/env python3
"""Evaluate trained SSD checkpoints on a split, under every evaluator setting.

    python scripts/evaluate.py checkpoints/ssd-p-hw-x050 --split val --score softmax   # a shipped model.pt
    python scripts/evaluate.py runs/ssd-p-hw-x050                    # best.pt on the test split
    python scripts/evaluate.py runs/ssd-p-hw-x050 --checkpoint last --split val
    python scripts/evaluate.py runs/ssd-p-hw-x050-q8-kd-j-fixed-e50 --checkpoint final   # after final compression
    python scripts/evaluate.py runs/ssd-p-hw-x050 --score softmax sigmoid --limit 2000   # quick look

For each score function (softmax as PF-Jet-SSD's Detect, sigmoid as the loss trains) the detections are
made once and scored by all 12 combinations of the evaluator's choices (pfjetlite.ssd.audit): PF-Jet-SSD's AP is
`pfjet+score0+pfjet11`, the standard AP `once+recall+area`. Writes <run>/eval/<checkpoint>-<split>.json and prints
a table. The data come from the local copy (--data-root), not from the path stored in the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")  # compressed checkpoints load through PQuantML on Keras' torch backend
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from pfjetlite.ssd.audit import STANDARD, THEIRS, all_variants, variant_name  # noqa: E402
from pfjetlite.ssd.boxes import GRID_LEVELS, detect, priors  # noqa: E402
from pfjetlite.ssd.config import pt_scale_value  # noqa: E402
from pfjetlite.ssd.data import make_ssd_dataset  # noqa: E402
from pfjetlite.ssd.train import NAMES, autocast, load_ssd_checkpoint  # noqa: E402


def checkpoint_path(run: Path, which: str) -> Path:
    """<run>/checkpoints/<which>.pt; for an exported run (checkpoints/<run>, pfjetlite.ssd.export) its model.pt."""
    if not (run / "checkpoints").is_dir() and (run / "model.pt").is_file():
        return run / "model.pt"
    if which.isdigit():
        return run / "checkpoints" / f"epoch_{int(which):03d}.pt"
    return run / "checkpoints" / f"{which}.pt"


@torch.no_grad()
def detections(model, cfg, loader, device, scores) -> tuple[dict, list]:
    """{score: [dets per event]}, [jets per event]."""
    pri = priors(GRID_LEVELS[:1]).to(device)
    dc = cfg.detect
    dets, jets_all = {s: [] for s in scores}, []
    for x, jets in loader:
        x = x.to(device, non_blocking=True)
        with autocast(cfg, device):
            loc, cls, reg = model(x, with_aux=False)
        for s in scores:
            dets[s] += detect(loc, cls, reg, pri, dc.conf, dc.nms, dc.top_k, s)
        jets_all += [j[j[:, 0] >= 0] for j in jets.numpy()]
    return dets, jets_all


def evaluate(run: Path, which: str, split: str, scores, data_root: Path, limit, device, workers: int) -> dict:
    path = checkpoint_path(run, which)
    model, cfg = load_ssd_checkpoint(path, device)
    model.eval()
    d = cfg.data
    ds = make_ssd_dataset(data_root, d.scheme, split, d.channels, limit, cfg.run.seed, norm=d.norm, scale=d.scale,
                          top_w=d.top_w, pt_scale=pt_scale_value(cfg))
    loader = torch.utils.data.DataLoader(ds, batch_size=100, shuffle=False, num_workers=workers,
                                         pin_memory=device.type == "cuda")
    t0 = time.time()
    dets, jets = detections(model, cfg, loader, device, scores)
    t1 = time.time()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = {"run": run.name, "checkpoint": path.name, "epoch": ck.get("epoch"), "split": split, "n_events": len(jets),
           "data": {"scheme": d.scheme, "top_w": d.top_w}, "detect": vars(cfg.detect) if hasattr(cfg.detect, "__dict__") else None,
           "scores": {}}
    for s in scores:
        out["scores"][s] = {
            "detections_per_event": sum(len(x) for x in dets[s]) / max(len(jets), 1),
            "ap": all_variants(NAMES, zip(dets[s], jets), cfg.detect.max_distance),
        }
    out["seconds"] = {"inference": t1 - t0, "ap": time.time() - t1}
    return out


def print_table(res: dict) -> None:
    variants = list(next(iter(res["scores"].values()))["ap"])
    head = f"{res['run']} {res['checkpoint']} (epoch {res['epoch']}) on {res['split']}, {res['n_events']} events"
    print(head)
    print(f"  {'evaluator (match+missed+summary)':36s}" + "".join(f"  {s:>26s}" for s in res["scores"]))
    for v in variants:
        tag = " (theirs)" if v == variant_name(THEIRS) else " (standard)" if v == variant_name(STANDARD) else ""
        cells = []
        for s in res["scores"]:
            a = res["scores"][s]["ap"][v]
            cells.append(f"{a['map']:.4f} ({a['ap_top']:.3f} {a['ap_V']:.3f} {a['ap_H']:.3f})")
        print(f"  {v + tag:36s}" + "".join(f"  {c:>26s}" for c in cells))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--checkpoint", default="best", help="best, last, or an epoch number")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--score", nargs="+", default=["softmax", "sigmoid"], choices=["softmax", "sigmoid"])
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "processed" / "jet_ssd_v1")
    ap.add_argument("--limit", type=int, default=None, help="random subset of events (a quick look; not a result)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None, help="JSON path (default <run>/eval/<checkpoint>-<split>.json)")
    ap.add_argument("--skip-done", action="store_true", help="skip runs whose JSON already exists (resume a batch)")
    a = ap.parse_args()
    device = torch.device(a.device)
    for run in a.runs:
        suffix = f"-limit{a.limit}" if a.limit else ""
        out = a.out or run / "eval" / f"{checkpoint_path(run, a.checkpoint).stem}-{a.split}{suffix}.json"
        if a.skip_done and out.exists():
            print(f"{run.name}: {out} exists, skipped", flush=True)
            continue
        res = evaluate(run, a.checkpoint, a.split, a.score, a.data_root, a.limit, device, a.workers)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        print_table(res)
        sys.stdout.flush()
        print(f"  -> {out} ({res['seconds']['inference']:.0f} s inference, {res['seconds']['ap']:.0f} s AP)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
