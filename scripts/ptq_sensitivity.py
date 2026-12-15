#!/usr/bin/env python3
"""Post-training quantization (PTQ) of a trained float SSD, one part at a time.

    python scripts/ptq_sensitivity.py runs/ssd-p-baseline-s0                       # every variant, full val split
    python scripts/ptq_sensitivity.py runs/ssd-p-baseline-s0 --limit 2000 --variants float all24 'input*'
    python scripts/ptq_sensitivity.py runs/ssd-p-baseline-s0 --list                # names only
    python scripts/ptq_sensitivity.py runs/ssd-p-hw-x050 --variants float 'mix_*'  # one group at 4 bits

No training: the checkpoint is converted (pfjetlite.models.ssd_pq), its lanes are set from `--calib-batches` training
batches (pfjetlite.models.ssd_pq.calibrate), and the val split is scored with both evaluators. Each "part" variant keeps
every lane at 24 bits (close to float: `all24` checks it) except the part under test; the "config" variants are the
full settings that QAT trains. The "mix_" variants start from W8A8 with an 8-bit input and the
float scale (`mix_base`) and put one group's weights (`mix_w4@<group>`) or the lanes one group reads (`mix_a4@<group>`)
at 4 bits; `mix_M1` and `mix_M2` are two mixed-precision configurations. Writes <run>/eval/ptq-<split>.json and prints a
table with the change against the float checkpoint and the cost (BOPs, EBOPs, weight memory).
"""
from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from pfjetlite.models.ssd_pq import calibrate, calibrate_percentile, compress_ssd, inference_view  # noqa: E402
from pfjetlite.ssd.boxes import GRID_LEVELS, priors  # noqa: E402
from pfjetlite.ssd.config import GROUPS, SSDCompressCfg, pt_scale_value  # noqa: E402
from pfjetlite.ssd.cost import cost_report  # noqa: E402
from pfjetlite.ssd.data import make_ssd_dataset  # noqa: E402
from pfjetlite.ssd.loss import MultiBoxLoss  # noqa: E402
from pfjetlite.ssd.train import evaluate_ssd, load_ssd_checkpoint  # noqa: E402

HIGH = 24  # "unquantized" width of the lanes that are not under test
BLOCKS = (0, 2, 3, 4, 6, 7, 8, 10, 11)  # backbone indices of the stem and the 8 depthwise blocks


def lanes_of(model, part: str):
    """The quantizers of one part of the inference path, by module name."""
    out = []
    for name, m in inference_view(model).named_modules():
        if type(m).__name__ != "Quantizer":
            continue
        data = bool(m.is_data)
        head_out = name.startswith("head1.") and name.endswith("output_quantizer")
        neck_inner = name.startswith("neck1.0.q_") and not name.endswith("q_in")
        is_input = name == "backbone.0.0.input_quantizer"
        if part == "input":
            ok = is_input
        elif part == "weights":
            ok = name.endswith("weight_quantizer") or name.endswith("q_slope")
        elif part == "acts":
            ok = data and not (is_input or head_out or neck_inner)
        elif part == "acts_backbone":
            ok = data and name.startswith("backbone.") and not is_input
        elif part == "acts_neck":  # the neck's input lanes and gate, and the heads' input lanes
            ok = data and (name.startswith("neck1.") and not neck_inner or
                           name.startswith("head1.") and name.endswith("input_quantizer"))
        elif part == "heads":
            ok = head_out
        elif part == "neck":
            ok = name.startswith("neck1.")
        elif part.startswith("lanes@"):  # the data lanes of one backbone module (a block or a pool)
            ok = data and name.startswith(f"backbone.{int(part[6:])}.") and not is_input
        elif part.startswith("block"):
            ok = name.startswith(f"backbone.{int(part[5:])}.") and not name.endswith("bias_quantizer")
        else:
            raise ValueError(part)
        if ok:
            out.append(m)
    return out


def set_width(q, bits: int) -> None:
    """A lane `bits` wide in total; the integer bits are set again by calibration."""
    with torch.no_grad():
        q.b.fill_(float(bits))
        q.i.fill_(0.0)
        q.f.copy_(q.b - q.k)


def variants() -> dict:
    """name -> (SSDCompressCfg overrides, [(part, bits)]) ; None = the float checkpoint itself."""
    hi = dict(weight_bits=HIGH, data_bits=HIGH, input_bits=HIGH, head_bits=HIGH, inner_bits=HIGH, bias_bits=HIGH)
    v = {"float": None, "all24": (hi, [])}
    for b in (8, 10, 12, 16, 20):
        v[f"input{b}"] = (hi, [("input", b)])
    v["acts8_backbone"] = (hi, [("acts_backbone", 8)])
    for j in range(12):  # each backbone module's data lanes alone at 8 bits: where the range breaks
        v[f"acts8@{j}"] = (hi, [(f"lanes@{j}", 8)])
    v["acts8_neck"] = (hi, [("acts_neck", 8)])
    for part in ("weights", "acts", "heads"):
        for b in (8, 6, 4):
            v[f"{part}{b}"] = (hi, [(part, b)])
    v["neck8"] = (hi, [("neck", 8)])
    for j in BLOCKS:
        v[f"block{j}_4"] = (hi, [(f"block{j}", 4)])
    v["W8A8_in16"] = ({}, [])
    v["W8A8_in8"] = (dict(input_bits=8), [])
    v["W6A8_in16"] = (dict(weight_bits=6), [])
    v["W4A8_in16"] = (dict(weight_bits=4), [])
    v["W4A4_in16"] = (dict(weight_bits=4, data_bits=4, head_bits=8), [])
    v["W4A4_in16_edge8"] = (dict(weight_bits=4, data_bits=4, head_bits=8, edge_weight_bits=8, edge_data_bits=8), [])
    # fixed ranges from the 99.99% quantile of each lane's inputs instead of the tracker's maximum (suffix _p)
    for name in ("input16", "input12", "acts8", "acts8_backbone", "acts8_neck", "W8A8_in16", "W8A8_in8"):
        v[name + "_p"] = (*v[name], "percentile")
    v.update(mixed_variants())
    return v


def mixed_variants() -> dict:
    """W8A8, 8-bit input, float scale, with one group at 4 bits; and the mixed configurations M1, M2."""
    base = {"input_bits": 8, "scale": "float"}
    v = {"mix_base": (base, [])}
    for g, group in enumerate(GROUPS):
        w = [8] * len(GROUPS)
        w[g] = 4
        v[f"mix_w4@{group}"] = ({**base, "group_weight_bits": w}, [])
        if g:  # the stem reads the input lane (input_bits)
            d = [None] + [8] * (len(GROUPS) - 1)
            d[g] = 4
            v[f"mix_a4@{group}"] = ({**base, "group_data_bits": d}, [])
    v["mix_M1"] = ({**base, "group_data_bits": [None, 8, 8, 8, 4, 4, 4, 4, 4, 8]}, [])
    v["mix_M2"] = ({**base, "group_weight_bits": [8, 8, 8, 8, 8, 4, 4, 4, 4, 4]}, [])
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run directory with checkpoints/<checkpoint>.pt, or a shipped "
                    "checkpoints/<run> with model.pt (a float run)")
    ap.add_argument("--checkpoint", default="best")
    ap.add_argument("--split", default="val", help="val for choices (test only for final results)")
    ap.add_argument("--limit", type=int, default=None, help="events of the split (default: all)")
    ap.add_argument("--calib-batches", type=int, default=16, help="training batches that set the lanes' ranges")
    ap.add_argument("--variants", nargs="*", default=None, help="names or patterns (default: all)")
    ap.add_argument("--list", action="store_true", help="print the variant names and exit")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "processed" / "jet_ssd_v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None, help="default: <run>/eval/ptq-<split>.json")
    ap.add_argument("--redo", action="store_true", help="run variants already in --out again (default: skip them, so "
                    "a stopped job resumes)")
    a = ap.parse_args()
    allv = variants()
    names = [n for n in allv if a.variants is None or any(fnmatch.fnmatch(n, p) for p in a.variants)]
    if a.list:
        print("\n".join(names))
        return 0
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False  # the 16- and 24-bit lanes need fp32 arithmetic
    torch.backends.cuda.matmul.allow_tf32 = False
    path = a.run / "checkpoints" / f"{a.checkpoint}.pt"
    if not path.is_file() and (a.run / "model.pt").is_file():  # a shipped run (pfjetlite.ssd.export)
        path = a.run / "model.pt"
    model, cfg = load_ssd_checkpoint(path, device)
    if cfg.compress.enabled:
        raise SystemExit("ptq_sensitivity needs a float run")
    cfg.run.amp, cfg.run.channels_last = "fp32", False
    d = cfg.data
    common = dict(norm=d.norm, scale=d.scale, top_w=d.top_w, pt_scale=pt_scale_value(cfg))
    val = make_ssd_dataset(a.data_root, d.scheme, a.split, d.channels, a.limit, cfg.run.seed, **common)
    train = make_ssd_dataset(a.data_root, d.scheme, "train", d.channels, a.calib_batches * cfg.optim.batch_size,
                             cfg.run.seed, **common)
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda")
    val_dl = torch.utils.data.DataLoader(val, batch_size=50, shuffle=False, **kw)
    calib = [x for x, _ in torch.utils.data.DataLoader(train, batch_size=cfg.optim.batch_size, shuffle=False, **kw)]
    loss_fn = MultiBoxLoss(priors(GRID_LEVELS[:1]), cfg.model.n_classes).to(device)
    out = a.out or a.run / "eval" / f"ptq-{a.split}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    results.setdefault("variants", {})
    results.update(run=a.run.name, checkpoint=path.name, split=a.split, high_bits=HIGH)
    same = results.get("n_events") == len(val) and results.get("calib_events") == len(train)
    if not same:  # another split size: the stored variants are not comparable
        results["variants"] = {}
    results.update(n_events=len(val), calib_events=len(train))
    ref = results["variants"].get("float", {}).get("map_std")
    for name in names:
        t0 = time.time()
        if name in results["variants"] and not a.redo:
            print(f"{name:18s} done before, skipped", flush=True)
            continue
        spec = allv[name]
        if spec is None:
            m = model
        else:
            over, parts = spec[0], spec[1]
            m = compress_ssd(copy.deepcopy(model), SSDCompressCfg(enabled=True, **over), d.norm)
            empty = [part for part, _ in parts if not lanes_of(m, part)]
            if empty:  # e.g. the stem's own lanes: its only data lane is the model input (variant input*)
                print(f"{name:18s} no lanes for {empty}, skipped", flush=True)
                results["variants"][name] = {"skipped": f"no lanes for {empty}"}
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(results, indent=2))
                continue
            for part, bits in parts:
                for q in lanes_of(m, part):
                    set_width(q, bits)
            calibrate(m, calib, device)  # weights' ranges (and the data lanes' maxima)
            if len(spec) > 2 and spec[2] == "percentile":
                calibrate_percentile(m, calib, device)
        r = evaluate_ssd(m, val_dl, loss_fn, cfg, device)
        cost = cost_report(m)["total"]
        rec = {"map_std": r["ap_std"]["map"], "ap_std": r["ap_std"], "map_pfjet": r["ap"]["map"],
               "detections_per_event": r["detections_per_event"], "cost": cost, "seconds": time.time() - t0}
        results["variants"][name] = rec
        if name == "float":
            ref = rec["map_std"]
        ref = ref if ref is not None else results["variants"].get("float", {}).get("map_std")
        delta = f"{rec['map_std'] - ref:+.4f}" if ref is not None else "   n/a"
        ebops = f"{cost['ebops']:.3e}" if cost.get("ebops") else "      -"
        print(f"{name:18s} std mAP {rec['map_std']:.4f} ({delta})  their {rec['map_pfjet']:.4f}  "
              f"det/ev {rec['detections_per_event']:5.1f}  BOPs {cost['bops']:.3e}  EBOPs {ebops}  "
              f"weights {cost['weight_memory_bits'] / 1e3:7.1f} kbit  {rec['seconds']:.0f} s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
