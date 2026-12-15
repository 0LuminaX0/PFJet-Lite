#!/usr/bin/env python3
"""One row per shipped run in checkpoints/: what the model is, what it costs, and how it scores on val.

    python scripts/summarize_checkpoints.py                   # writes checkpoints/index.csv and prints it
    python scripts/summarize_checkpoints.py --no-cost         # from the JSON/YAML files only (no params, no BOPs)

Columns:
  run               the folder name
  width             the network: J (the released PFJet-SSD widths), or P's widths scaled by this factor (1.0 = P)
  weight_bits       weight bits of a compressed run ("mixed" for per-group bits), "float" otherwise
  data_bits         activation bits of a compressed run, "float" otherwise
  sparsity          PDP's target fraction of pruned output channels (0 = no pruning)
  teacher           yes if distilled from a teacher
  seed, epochs      run.seed and the epochs trained (every PQuantML stage counted)
  checkpoint        the checkpoint model.pt holds (best, last-bn, final-small, ...); empty if no weights are shipped
  params            weights and biases of the shipped model's convolutions (BN folded in compressed models); for a
                    float model BatchNorm and PReLU are not counted (P: 106,102 here, 111,228 with them)
  params_nonzero    the same without the weights that are exactly zero
  bops              bit operations per event of the shipped model (MACs x weight bits x input bits; 32 bits if float)
  best_val_map_std  best standard val mAP over the logged epochs (fine-tuning epochs only for a pruned run)
  model_val_map_std standard val mAP of model.pt itself
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from pfjetlite.models.ssd_torch import WIDTHS_J, WIDTHS_P  # noqa: E402

COLUMNS = ("run", "width", "weight_bits", "data_bits", "sparsity", "teacher", "seed", "epochs", "checkpoint", "params",
           "params_nonzero", "bops", "best_val_map_std", "model_val_map_std")


def width_of(widths: list[int]) -> str:
    if list(widths) == list(WIDTHS_J):
        return "J"
    for f in (1.0, 0.75, 0.5, 0.35, 0.25, 0.15):
        if list(widths) == [max(1, round(w * f)) for w in WIDTHS_P]:
            return str(f)
    return f"{sum(widths) / sum(WIDTHS_P):.3f}"


def best_logged(recs: list[dict], pruned: bool) -> float | None:
    vals = [r["val_map_std"] for r in recs if "val_map_std" in r and (not pruned or r.get("stage") == "fine_tuning")]
    return max(vals) if vals else None


def shipped(path: Path, cost: bool) -> dict:
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=True)
    out = {"checkpoint": ck.get("checkpoint", ""),
           "model_val_map_std": ck.get("val_map_std", (ck.get("val") or {}).get("val_map_std"))}
    if cost:
        from pfjetlite.ssd.cost import cost_report
        from pfjetlite.ssd.train import load_ssd_checkpoint

        model, _ = load_ssd_checkpoint(path, torch.device("cpu"))
        total = cost_report(model.eval())["total"]
        out.update(params=total["params"], params_nonzero=total["params_nonzero"], bops=f"{total['bops']:.4g}")
    return out


def row(run: Path, cost: bool) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    summary = json.loads((run / "summary.json").read_text())
    recs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    c, k = cfg.get("compress") or {}, cfg.get("distill") or {}
    on = bool(c.get("enabled"))
    mixed = c.get("group_weight_bits") or c.get("group_data_bits") or c.get("edge_weight_bits") or c.get("edge_data_bits")
    pruned = on and c.get("pruning") is not None
    r = {"run": run.name, "width": width_of(cfg["model"]["widths"]),
         "weight_bits": ("mixed" if mixed else c["weight_bits"]) if on else "float",
         "data_bits": ("mixed" if mixed or c.get("early_data_bits") else c["data_bits"]) if on else "float",
         "sparsity": c.get("sparsity", 0.0) if pruned else 0.0, "teacher": "yes" if k.get("teacher") else "no",
         "seed": cfg["run"]["seed"], "epochs": summary.get("epochs"), "checkpoint": "", "params": "", "params_nonzero": "", "bops": "",
         "best_val_map_std": best_logged(recs, pruned), "model_val_map_std": ""}
    if (run / "model.pt").is_file():
        r.update(shipped(run / "model.pt", cost))
    for key in ("best_val_map_std", "model_val_map_std"):
        if isinstance(r[key], float):
            r[key] = f"{r[key]:.4f}"
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default <dir>/index.csv)")
    ap.add_argument("--no-cost", action="store_true", help="skip loading the models (params and BOPs left empty)")
    a = ap.parse_args()
    runs = sorted(p for p in a.dir.iterdir() if (p / "config.yaml").is_file())
    rows = [row(r, not a.no_cost) for r in runs]
    out = a.out or a.dir / "index.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in COLUMNS}
    print("  ".join(c.ljust(widths[c]) for c in COLUMNS))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in COLUMNS))
    print(f"\n{len(rows)} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
