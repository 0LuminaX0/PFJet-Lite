"""Compare runs with a reference by a noise rule on the mAP.

A run is read at its selected epoch (the best standard val mAP, as `run.select: standard` picks `best.pt`), or from
an evaluation file (`<run>/eval/best-<split>.json`, scripts/evaluate.py). A candidate is compared with the mean of the
reference runs (normally the 3 seeds of the corrected baseline): a difference below `NOISE_MAP` in either direction
is "no measurable effect".
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

NOISE_MAP = 0.005  # two standard deviations of one run against a 3-seed mean (val std 0.0022 / 0.0017)
CLASSES = ("top", "V", "H")
STANDARD_KEY = "once+recall+area"  # the standard AP in scripts/evaluate.py's output (pfjetlite.ssd.audit)


@dataclass(frozen=True)
class RunScore:
    name: str
    epoch: int
    map: float
    ap: dict  # class -> AP
    source: str  # "val" (metrics.jsonl) or the evaluation file's split


def val_score(run_dir: str | Path) -> RunScore:
    """The epoch with the best standard val mAP in metrics.jsonl (ties: the earliest, as best.pt keeps it)."""
    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "val_map_std" in r]
    if not rows:
        raise ValueError(f"{run_dir}: no validated epoch in metrics.jsonl")
    best = max(rows, key=lambda r: (r["val_map_std"], -r["epoch"]))
    ap = best["val_ap_std"]
    return RunScore(run_dir.name, int(best["epoch"]), float(best["val_map_std"]),
                    {c: float(ap[f"ap_{c}"]) for c in CLASSES}, "val")


def eval_score(run_dir: str | Path, split: str = "test", checkpoint: str = "best", score: str = "softmax") -> RunScore:
    """The standard AP from `<run>/eval/<checkpoint>-<split>.json` (written by scripts/evaluate.py)."""
    run_dir = Path(run_dir)
    ev = json.loads((run_dir / "eval" / f"{checkpoint}-{split}.json").read_text())
    ap = ev["scores"][score]["ap"][STANDARD_KEY]
    return RunScore(run_dir.name, int(ev["epoch"]), float(ap["map"]), {c: float(ap[f"ap_{c}"]) for c in CLASSES},
                    split)


def verdict(delta: float, threshold: float = NOISE_MAP) -> str:
    if delta >= threshold:
        return "better"
    if delta <= -threshold:
        return "worse"
    return "no measurable effect"


def reference_stats(refs: list[RunScore]) -> dict:
    if not refs:
        raise ValueError("at least one reference run is needed")
    maps = [r.map for r in refs]
    return {"n": len(refs), "map_mean": statistics.fmean(maps),
            "map_std": statistics.stdev(maps) if len(maps) > 1 else float("nan"),
            "ap_mean": {c: statistics.fmean(r.ap[c] for r in refs) for c in CLASSES}}


def compare(candidates: list[RunScore], refs: list[RunScore], threshold: float = NOISE_MAP) -> dict:
    """Per candidate: its mAP, the difference from the reference mean (overall and per class) and the verdict."""
    ref = reference_stats(refs)
    rows = []
    for c in candidates:
        d = c.map - ref["map_mean"]
        rows.append({"run": c.name, "epoch": c.epoch, "source": c.source, "map": c.map, "delta": d,
                     "delta_ap": {k: c.ap[k] - ref["ap_mean"][k] for k in CLASSES},
                     "verdict": verdict(d, threshold)})
    return {"reference": {"runs": [r.name for r in refs], **ref}, "threshold": threshold, "candidates": rows}
