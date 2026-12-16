"""A trained SSD run as the hardware side needs it: the final compressed network and how to check a port of it.

`final_model` loads a run's checkpoint (best.pt, final.pt, final-small.pt or an exported model.pt), applies
PQuantML's final compression if the checkpoint has not had it (the stored weights become the deployed values: folded
Conv+BN, rounded to their grids, pruned weights at zero) and, for a pruned run, removes the dead channels
(pfjetlite.ssd.channels), so the network is the one whose cost the run reports. `write_package` then writes:

- `model_final.pt`: that network as a checkpoint `pfjetlite.ssd.train.load_ssd_checkpoint` reads like any other;
- `config.yaml`: its config (widths after the channel export, bits per group, data scaling);
- `layers.json`: every convolution on the inference path with its shape, weight bits, input bits, non-zero weights
  and BOPs, every data lane's [k, i, f], and the totals;
- `weights.npz`: every convolution's deployed weight and bias, and its weight quantizer's [k, i, f] per channel;
- `reference.npz`: input images (already scaled as the network reads them) and the outputs they must give;
- `README.md`: what the files are and how to use them.

The package checks itself before it is written: the reloaded `model_final.pt` must give `reference.npz`'s outputs
exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .train import load_ssd_checkpoint, stage_state


def checkpoint_of(path: str | Path, which: str = "best") -> Path:
    """A checkpoint file as given; in a run folder checkpoints/<which>.pt (a number: epoch_NNN.pt); in an exported
    folder (checkpoints/<run>) its model.pt."""
    p = Path(path)
    if p.is_file():
        return p
    if (p / "checkpoints").is_dir():
        return p / "checkpoints" / (f"epoch_{int(which):03d}.pt" if which.isdigit() else f"{which}.pt")
    if (p / "model.pt").is_file():
        return p / "model.pt"
    raise FileNotFoundError(f"no checkpoint in {p} (a run folder, an exported folder or a .pt file)")


def final_model(path: str | Path, device="cpu"):
    """(model in eval mode, its SSDConfig, notes): the checkpoint's network after final compression and, if the run
    pruned, without its dead channels."""
    device = torch.device(device)
    path = Path(path)
    model, cfg = load_ssd_checkpoint(path, device)
    if not cfg.compress.enabled:
        raise ValueError(f"{path}: a float run; only compressed (QAT) runs have a hardware form")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    notes = {"source": path.name, "epoch": ck.get("epoch"), "val_map_std": (ck.get("val") or {}).get("val_map_std")}
    if "final_compression" in ck:
        notes["final_compression"] = "already in the checkpoint"
    else:
        from pquant.core.torch.layers import apply_final_compression

        apply_final_compression(model)
        notes["final_compression"] = "applied"
    if cfg.compress.pruning is not None:
        from .channels import remove_dead_channels_of_run

        model, cfg, rep = remove_dead_channels_of_run(model, cfg, device)
        notes["channels"] = {"widths_before": rep["widths_before"], "widths": rep["widths"],
                             "removed": {str(k): v for k, v in rep["removed"].items()}}
    return model.eval(), cfg, notes


def _convs(model):
    from pfjetlite.models.ssd_pq import inference_view

    return [(n, m) for n, m in inference_view(model).named_modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d))]


def _deployed(m) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The weight and bias the layer computes with (after final compression: `_weight` and `_bias` for PQuantML)."""
    if hasattr(m, "_weight"):
        b = getattr(m, "_bias", None)
        return m._weight.detach(), (b.detach() if b is not None else None)
    return m.weight.detach(), (m.bias.detach() if m.bias is not None else None)


def layer_table(model) -> dict:
    """Per convolution: shape, bits, non-zero weights, BOPs (pfjetlite.ssd.cost); per data lane its [k, i, f]."""
    from pfjetlite.models.ssd_pq import lane_bits

    from .cost import cost_report

    rep = cost_report(model)
    keep = ("layer", "type", "groups", "positions", "weights", "weights_nonzero", "weight_bits", "input_bits", "bops",
            "weight_memory_bits")
    shapes = {n: list(m.weight.shape) for n, m in _convs(model)}
    layers = [{**{k: r[k] for k in keep}, "shape": shapes[r["layer"]]} for r in rep["layers"]]
    return {"total": rep["total"], "layers": layers, "lanes": lane_bits(model)}


def width_problems(cfg, table: dict, allowed=(4, 8), pow2: bool = True) -> list[str]:
    """Why the network does not fit a port that takes only `allowed` bit widths for weights and data, and with
    `pow2` every step a power of two; [] when it fits. Biases are not checked: they sit at `compress.bias_bits`, the
    accumulator's side."""
    def fits(b) -> bool:  # float-scale lanes carry real-valued [k, i, f]: their sum is b up to float32 error
        return abs(float(b) - round(float(b))) < 1e-4 and round(float(b)) in set(allowed)

    out = []
    if pow2 and cfg.compress.scale != "pow2":
        out.append(f"compress.scale is {cfg.compress.scale}: the steps are not powers of two")
    for r in table["layers"]:
        for key in ("weight_bits", "input_bits"):
            if not fits(r[key]):
                out.append(f"{r['layer']}: {key} {r[key]:g}")
    for name, (k, i, f) in table["lanes"].items():
        if not fits(k + i + f) or (pow2 and float(f) != round(f)):
            out.append(f"lane {name}: [k, i, f] = [{k:g}, {i:g}, {f:g}]")
    return out


def weight_arrays(model) -> dict[str, np.ndarray]:
    out = {}
    for name, m in _convs(model):
        w, b = _deployed(m)
        out[f"{name}.weight"] = w.cpu().numpy()
        if b is not None:
            out[f"{name}.bias"] = b.cpu().numpy()
        q = getattr(m, "weight_quantizer", None)
        if q is not None:
            out[f"{name}.weight_kif"] = np.stack([t.detach().float().cpu().numpy() for t in q.get_quantization_bits()])
    return out


@torch.no_grad()
def outputs(model, x: torch.Tensor) -> dict[str, np.ndarray]:
    loc, cls, reg = model.eval()(x, with_aux=False)
    return {"loc": loc.cpu().numpy(), "cls": cls.cpu().numpy(), "reg": reg.cpu().numpy()}


def write_package(model, cfg, notes: dict, inputs: torch.Tensor, out_dir: str | Path, extra: dict | None = None,
                  allowed_bits=None, pow2: bool = True) -> dict:
    """Write the package (module docstring) for `model` and reference `inputs` (N, 3, H, W, scaled as the dataset
    scales them). Returns the summary also stored in layers.json. With `allowed_bits` (e.g. (4, 8)) a network with
    any other weight or data width, or (with `pow2`) a step that is not a power of two, is refused before anything
    is written."""
    if allowed_bits:
        bad = width_problems(cfg, layer_table(model), allowed_bits, pow2)
        if bad:
            raise ValueError(f"not only {sorted(allowed_bits)}-bit weights and data"
                             f"{' on power-of-two steps' if pow2 else ''}: "
                             + "; ".join(bad[:8]) + (f" (and {len(bad) - 8} more)" if len(bad) > 8 else ""))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    x = inputs.to(device)
    ref = outputs(model, x)
    ck = {"model": model.state_dict(), "config": cfg.to_dict(), "pq_stage": stage_state(model),
          "final_compression": notes, "epoch": notes.get("epoch")}
    torch.save(ck, out_dir / "model_final.pt")
    reloaded, _ = load_ssd_checkpoint(out_dir / "model_final.pt", device)
    again = outputs(reloaded, x)
    for k in ref:
        if not np.array_equal(ref[k], again[k]):
            raise RuntimeError(f"model_final.pt does not reproduce its outputs ({k}): not writing a broken package")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    table = layer_table(model)
    summary = {"notes": notes, **(extra or {}), "total": table["total"],
               "reference": {"events": int(x.shape[0]), "input_shape": list(x.shape[1:]),
                             "outputs": {k: list(v.shape) for k, v in ref.items()}}}
    (out_dir / "layers.json").write_text(json.dumps({**summary, "layers": table["layers"], "lanes": table["lanes"]},
                                                    indent=2, default=float), encoding="utf-8")
    np.savez_compressed(out_dir / "weights.npz", **weight_arrays(model))
    np.savez_compressed(out_dir / "reference.npz", x=x.cpu().numpy(), **ref)
    (out_dir / "README.md").write_text(readme(cfg, summary, table), encoding="utf-8")
    return summary


def readme(cfg, summary: dict, table: dict) -> str:
    t, notes, ref = summary["total"], summary["notes"], summary["reference"]
    c = cfg.compress
    groups = ("stem", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "heads")
    bits = [(f"weights {c.weight_bits}, data {c.data_bits}, input {c.input_bits}, biases {c.bias_bits}, "
            f"scale {c.scale}")]
    if c.group_weight_bits:
        bits.append("weights per group: " + ", ".join(f"{g} {b or c.weight_bits}" for g, b in zip(groups, c.group_weight_bits)))
    if c.group_data_bits:
        bits.append("data lanes per group (the lanes the group reads): "
                    + ", ".join(f"{g} {b or c.data_bits}" for g, b in zip(groups, c.group_data_bits) if g != "stem"))
    pruning = "no channels to remove (the config has no pruning; a `final-small` checkpoint has had its export)"
    if "channels" in notes:
        ch = notes["channels"]
        pruning = (f"pruned (PDP, structured): widths {ch['widths_before']} -> {ch['widths']}; the removed channels "
                   "were exactly zero, so the outputs are unchanged")
    lines = [
        "# Final compressed network", "",
        (f"From `{notes['source']}` (epoch {notes['epoch']}, logged standard val mAP {notes.get('val_map_std')}); "
        f"final compression: {notes['final_compression']}; {pruning}."), "",
        (f"- Parameters {t['params']:,} ({t['params_nonzero']:,} non-zero), BOPs {t['bops']:.3e}, "
        f"weight memory {t['weight_memory_bits'] / 1e3:.1f} kbit, EBOPs {t.get('ebops') or 0:.3e}"),
        "- Bits: " + "; ".join(bits), "",
        "## Files", "",
        "| File | What |", "|---|---|",
        "| `model_final.pt` | the network, loadable with the repository (below) |",
        "| `config.yaml` | its config: widths, bits per group, data scaling |",
        ("| `layers.json` | every convolution (shape, weight and input bits, non-zero weights, BOPs), every data lane's "
        "[k, i, f] (sign, integer and fraction bits), totals |"),
        ("| `weights.npz` | every convolution's deployed weight and bias (`<layer>.weight`, `<layer>.bias`) and its "
        "weight quantizer's [k, i, f] per output channel (`<layer>.weight_kif`) |"),
        (f"| `reference.npz` | `x`: {ref['events']} input images {ref['input_shape']}, already scaled; `loc`, `cls`, "
        f"`reg`: the outputs the network gives on them {ref['outputs']} |"), "",
        "## Load it", "",
        "```python",
        "from pfjetlite.ssd.train import load_ssd_checkpoint  # KERAS_BACKEND=torch, the repository's corrected PQuantML",
        "model, cfg = load_ssd_checkpoint('model_final.pt', 'cpu')",
        "loc, cls, reg = model.eval()(x, with_aux=False)",
        "```", "",
        "A port is correct when it gives `reference.npz`'s outputs on its inputs.", "",
        "## Inputs", "",
        (f"Three channels ({', '.join(cfg.data.channels)}) on the 340 × 360 η × φ grid, each cell's energy scaled "
        f"by `{cfg.data.norm}` (`pfjetlite.ssd.data.normalise`). The dataset does it: "
        "`pfjetlite.ssd.data.make_ssd_dataset(root, scheme, split, channels, norm=..., ...)` returns "
        "(image, jets) pairs; `scripts/evaluate.py` shows the path from events to detections and AP."), "",
        "## Outputs", "",
        ("One prediction per cell of the last grid (44 × 46 = 2,024 cells, one 46 × 46-pixel anchor each): `loc` "
        "the box centre's shift from the anchor (Δη, Δφ), `cls` 4 class scores (background, top, W/Z, H; softmax), "
        "`reg` the jet's pT. Detection (score threshold, NMS) runs after the network: `pfjetlite.ssd.boxes.detect`."), "",
        "## Edge cases", "",
        ("- Folded Conv+BN: the BatchNorm is inside the weights and biases; the biases are stored at "
        f"{c.bias_bits} bits."),
        ("- Structured pruning acts on the pointwise (1 × 1) folds only (and the stem with `prune: "
        "pointwise_stem`): never the depthwise folds, the heads or ECA; the last backbone fold feeds the neck and is "
        "kept whole. A pruned channel is removed together with the depthwise channel that reads it."),
        ("- Weights rounded to zero stay in the tensors: `layers.json` gives the non-zero count per layer, which BOPs "
        "count."),
        ("- A data lane's [k, i, f] holds for the whole tensor (fixed during training: `dynamic: never`), a weight "
        "lane's per output channel. With `scale: float` the step is not a power of two: the grid is max|w| / "
        "(2^(b−k) − 1) per channel."),
        "",
    ]
    return "\n".join(lines)
