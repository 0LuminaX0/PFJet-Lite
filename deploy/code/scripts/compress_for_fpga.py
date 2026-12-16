#!/usr/bin/env python3
"""Write trained SSD runs' final compressed networks for the hardware side (pfjetlite.ssd.deploy).

    KERAS_BACKEND=torch python scripts/compress_for_fpga.py --fpga-set --out deploy --val-events 2000

    KERAS_BACKEND=torch python scripts/compress_for_fpga.py checkpoints/ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale \\
        --out deploy/w4b1to4
    KERAS_BACKEND=torch python scripts/compress_for_fpga.py runs/ssd-p-hw-x035-q8-kd-j-fixed-pdp40 --checkpoint best \\
        --out deploy/x035-pdp40 --val-events 2000

The run is a run folder (checkpoints/<--checkpoint>.pt), an exported folder (model.pt) or a .pt file. The script
applies PQuantML's final compression if the checkpoint has not had it, removes the dead channels of a pruned run,
takes --events reference images from the data (--synthetic: random sparse images, when no data are at hand), and
writes model_final.pt, config.yaml, layers.json, weights.npz, reference.npz and a README into --out. With
--val-events N it also scores the checkpoint before and after on N val events: the two must agree.

Several runs go to --out/<run name>, one package each, with models.csv and a README listing them. --fpga-set packages
the models chosen for the FPGA tests (FPGA_SET: 4- and 8-bit weights and data, power-of-two steps except the members
of FLOAT_SCALE) into --out/<short name>. --bits 4 8 refuses any network with another weight or data width or a step
that is not a power of two; --fpga-set sets it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from pfjetlite.ssd.config import pt_scale_value  # noqa: E402
from pfjetlite.ssd.deploy import checkpoint_of, final_model, write_package  # noqa: E402


# The models for the FPGA tests (2026-12-16): seed 0 of each, as in the paper's table (not the best seed on val); 4-
# and 8-bit weights and data, 16-bit biases. From the smallest to the largest: target B, target A, the main model,
# 0.35x unpruned as the unpruned reference, and Kenza's model (the first example above): 4-bit weights in blocks 1-4,
# 31,245 parameters of which 29,545 are non-zero, on the float scale (FLOAT_SCALE: a step per channel that is not a
# power of two, so a multiplier where the others need a shift). Left out: 0.15x width (4,577 parameters, below target
# B on both size and score), 10-bit early lanes, 6-bit runs, and 0.5x W8A8 unpruned (31,245, all non-zero).
FPGA_SET = {
    "x025-pdp60-w8a8": "checkpoints/ssd-p-hw-x025-q8-kd-j-fixed-pdp60-e100",  # 0.25x, pruned 60 %, target B: 4,207
    "x035-pdp40-w8a8": "checkpoints/ssd-p-hw-x035-q8-kd-j-fixed-pdp40-e100",  # 0.35x, pruned 40 %, target A: 9,752
    "x050-pdp50-w8a8": "checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-pdp50",       # 0.5x, pruned 50 %, main model: 13,120
    "x035-w8a8": "checkpoints/ssd-p-hw-x035-q8-kd-j-fixed-e50",               # 0.35x width: 17,282
    "x050-w4b1to4-fscale": "checkpoints/ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale",  # Kenza's: 31,245
}
FLOAT_SCALE = {"x050-w4b1to4-fscale"}  # set members whose steps need not be powers of two


def data_root(cfg, override: str | None) -> Path:
    root = Path(override or cfg.data.root)
    return root if root.is_absolute() else ROOT / root


def dataset(cfg, root: Path, split: str, n: int):
    from pfjetlite.ssd.data import make_ssd_dataset

    d = cfg.data
    return make_ssd_dataset(str(root), d.scheme, split, d.channels, n, 0, norm=d.norm, scale=d.scale, top_w=d.top_w,
                            pt_scale=pt_scale_value(cfg))


def synthetic_inputs(n: int, shape, seed: int = 0) -> torch.Tensor:
    """Sparse non-negative images (about 0.5 % of the cells hold energy, as in the data), scaled by log1p."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, *shape)
    hit = torch.rand(n, *shape, generator=g) < 0.005
    x[hit] = torch.log1p(torch.rand(int(hit.sum()), generator=g) * 50)
    return x


def score(model, cfg, root: Path, n: int, device) -> float:
    from pfjetlite.ssd.boxes import GRID_LEVELS, priors
    from pfjetlite.ssd.loss import MultiBoxLoss
    from pfjetlite.ssd.train import evaluate_ssd

    ds = dataset(cfg, root, "val", n)
    dl = torch.utils.data.DataLoader(ds, batch_size=50, shuffle=False)
    loss_fn = MultiBoxLoss(priors(GRID_LEVELS[:1]), cfg.model.n_classes).to(device)  # the scores need no loss
    return float(evaluate_ssd(model, dl, loss_fn, cfg, device)["ap_std"]["map"])


def package(run: Path, out: Path, a, device) -> dict:
    path = checkpoint_of(run, a.checkpoint)
    model, cfg, notes = final_model(path, device)
    if a.synthetic:
        from pfjetlite.models.ssd_torch import INPUT_SHAPE

        x = synthetic_inputs(a.events, INPUT_SHAPE)
    else:
        ds = dataset(cfg, data_root(cfg, a.data_root), a.split, a.events)
        x = torch.stack([ds[i][0] for i in range(min(a.events, len(ds)))])
    extra = {"run": run.name}
    if a.val_events:
        from pfjetlite.ssd.train import load_ssd_checkpoint

        root = data_root(cfg, a.data_root)
        before_model, before_cfg = load_ssd_checkpoint(path, device)
        extra["val_check"] = {"events": a.val_events, "before": score(before_model, before_cfg, root, a.val_events, device),
                              "after": score(model, cfg, root, a.val_events, device)}
        print(f"val standard mAP on {a.val_events} events: checkpoint {extra['val_check']['before']:.4f}, "
              f"final network {extra['val_check']['after']:.4f}")
    summary = write_package(model, cfg, notes, x, out, extra, allowed_bits=a.bits,
                            pow2=out.name not in FLOAT_SCALE)
    t = summary["total"]
    print(f"{path} -> {out}: {t['params']:,} parameters ({t['params_nonzero']:,} non-zero), BOPs {t['bops']:.3e}, "
          f"{notes['final_compression']}" + (f", widths {notes['channels']['widths']}" if "channels" in notes else ""))
    print(json.dumps(summary["reference"]))
    c = cfg.compress
    return {"name": out.name, "run": run.name, "params": t["params"], "params_nonzero": t["params_nonzero"],
            "bops": f"{t['bops']:.3e}", "weight_memory_kbit": round(t["weight_memory_bits"] / 1e3, 1),
            "weight_bits": by_group(c.weight_bits, c.group_weight_bits),
            "data_bits": by_group(c.data_bits, c.group_data_bits), "input_bits": c.input_bits,
            "bias_bits": c.bias_bits, "scale": c.scale, "pruned": pruning(run, notes),
            "logged_val_map_std": notes.get("val_map_std"),
            "val_map_before": (extra.get("val_check") or {}).get("before"),
            "val_map_after": (extra.get("val_check") or {}).get("after")}


def by_group(bits: int, groups) -> str:
    """'8', or with bits per group (stem, b1-b8, heads) e.g. '4/8 by group'."""
    values = sorted({b or bits for b in groups}) if groups else [bits]
    return "/".join(map(str, values)) + (" by group" if len(values) > 1 else "")


def pruning(run: Path, notes: dict) -> float:
    """PDP's target sparsity from checkpoints/index.csv (a shipped `final-small` model has had its export and its
    config no longer names the pruning); for a run not listed there, the fraction of channels the export removed."""
    import csv

    index = ROOT / "checkpoints" / "index.csv"
    name = run.parent.name if run.is_file() else run.name
    for r in csv.DictReader(open(index, encoding="utf-8")) if index.is_file() else ():
        if r["run"] == name:
            return float(r["sparsity"] or 0)
    if "channels" in notes:
        before, after = sum(notes["channels"]["widths_before"]), sum(notes["channels"]["widths"])
        return round(1 - after / before, 3)
    return 0.0


def write_index(rows: list[dict], out: Path, a) -> None:
    import csv

    with open(out / "models.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    val = f"val mAP on {a.val_events} events, final network" if a.val_events else "logged val mAP"
    lines = ["# Final compressed networks", "",
             "One folder per network, each with its own README (files, how to load it, inputs, outputs). A port of a "
             "network is correct when it gives its `reference.npz` outputs on its inputs.", "",
             f"| Folder | Run | Parameters (non-zero) | BOPs | Weight memory | Bits (weights / data / biases) | PDP "
             f"target | Steps | {val} |",
             "|---|---|---:|---:|---:|---|---:|---|---:|"]
    for r in rows:
        v = r["val_map_after"] if a.val_events else r["logged_val_map_std"]
        score = "—" if v is None else f"{v:.4f}"
        pruned = f"{r['pruned']:.0%}" if r["pruned"] else "—"
        steps = "power of two" if r["scale"] in (None, "pow2") else "float (a multiplier per channel)"
        lines.append(f"| `{r['name']}/` | `{r['run']}` | {r['params']:,} ({r['params_nonzero']:,}) | {r['bops']} | "
                     f"{r['weight_memory_kbit']} kbit | {r['weight_bits']} / {r['data_bits']} / {r['bias_bits']} | "
                     f"{pruned} | {steps} | {score} |")
    lines += ["", "A run name without `-s1` or `-s2` is seed 0. With power-of-two steps (`scale: pow2`) a value is an "
              "integer times 2^-f; with the float scale the step is max|w| / (2^(b-k) - 1) per channel (each network's "
              "README, Edge cases). Bits by group: the groups are the stem, blocks 1-8 and the heads, as in "
              "`config.yaml` (`compress.group_weight_bits`). To load `model_final.pt` in PyTorch, use the PFJet-Lite "
              "repository with its patched PQuantML (`python scripts/setup_pquantml.py`). A port that does not use "
              "PyTorch needs only `weights.npz`, `layers.json` and `reference.npz`.", "",
              "Made with `scripts/compress_for_fpga.py` of PFJet-Lite; `models.csv` holds the same table.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="*", help="run folders, exported folders or .pt files")
    ap.add_argument("--fpga-set", action="store_true", help="the models chosen for the FPGA tests (FPGA_SET)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best", help="in a run folder: best, last, final, final-small or a number")
    ap.add_argument("--events", type=int, default=16, help="reference images")
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-root", help="the prepared data (default: the config's data.root under the repository)")
    ap.add_argument("--synthetic", action="store_true", help="random sparse reference images instead of data")
    ap.add_argument("--val-events", type=int, default=0, help="score before and after on this many val events")
    ap.add_argument("--bits", type=int, nargs="+", help="refuse other weight or data widths (--fpga-set: 4 8)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    if a.fpga_set:
        a.bits = a.bits or [4, 8]
        jobs = [(ROOT / run, a.out / name) for name, run in FPGA_SET.items()]
        jobs += [(r, a.out / (r.stem if r.is_file() else r.name)) for r in a.runs]
    elif len(a.runs) == 1:
        jobs = [(a.runs[0], a.out)]
    elif a.runs:
        jobs = [(r, a.out / (r.stem if r.is_file() else r.name)) for r in a.runs]
    else:
        ap.error("give a run or --fpga-set")
    rows = [package(run, out, a, device) for run, out in jobs]
    if len(jobs) > 1 or a.fpga_set:
        write_index(rows, a.out, a)
        print(f"{len(rows)} packages and their index in {a.out}")


if __name__ == "__main__":
    main()
