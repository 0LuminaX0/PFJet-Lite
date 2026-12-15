"""Cost of the inference path, float or compressed.

* **MACs**: multiply-accumulates of the convolutions per event (batch 1), counting only non-zero weights, so pruning
  and weights rounded to zero lower them.
* **BOPs**: the same sum with every MAC weighted by its weight bits times its input bits (32 x 32 for a float layer).
  It counts what the network computes per event, consistently for every model. Pools, activations, L2Norm and the
  ECA product carry no MACs and are not counted (their cost is in EBOPs).
* **EBOPs**: PQuantML's `get_ebops` on the inference path (grouped and depthwise convolutions counted as fixed in
  third_party/pquantml.patch), with the per-layer split; its conventions differ between layer types. None for a float
  model.
* **Parameters**: non-zero weights and biases of the deployed inference path (folded weights after the fold).
* **Weight memory** (`weight_memory_bits`): the bits that store the convolutions' non-zero weights, each at its own
  width (32 for a float layer); the folded biases are not in it (16 bits each, the same in every compressed model).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pfjetlite.models.ssd_torch import INPUT_SHAPE, JetSSD

FLOAT_BITS = 32


def _is_pq(m: nn.Module) -> bool:
    return hasattr(m, "weight_quantizer") and hasattr(m, "_weight")


def _bits(q) -> torch.Tensor:
    k, i, f = q.get_quantization_bits()
    return (k + i + f).detach().float()


def _weight_and_bits(m: nn.Module) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Deployed weight, its bits per weight, and the input lane's bits."""
    if _is_pq(m):
        w = m.weight.detach()
        if getattr(m, "enable_quantization", True):
            wb = m.weight_quantizer.get_total_bits(m._weight.shape).detach().float()
            ib = float(_bits(m.input_quantizer).max()) if m.quantize_input else FLOAT_BITS
        else:
            wb, ib = torch.full_like(w, FLOAT_BITS), FLOAT_BITS
        return w, wb, ib
    return m.weight.detach(), torch.full_like(m.weight, FLOAT_BITS), FLOAT_BITS


@torch.no_grad()
def cost_report(model: JetSSD, input_shape=INPUT_SHAPE) -> dict:
    from pfjetlite.models.ssd_pq import inference_view

    view = inference_view(model)
    layers, sizes = {}, {}
    for name, m in view.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            layers[name] = m

    def hook(name):
        def f(mod, inp, out):
            sizes[name] = int(out[0, 0].numel())  # output positions of one channel
        return f

    handles = [m.register_forward_hook(hook(n)) for n, m in layers.items()]
    was = model.training
    model.eval()
    try:
        dev = next(model.parameters()).device
        model(torch.zeros(1, *input_shape, device=dev), with_aux=False)
    finally:
        model.train(was)
        for h in handles:
            h.remove()

    rows, total = [], {"macs": 0.0, "bops": 0.0, "params": 0, "params_nonzero": 0, "weight_memory_bits": 0.0}
    for name, m in layers.items():
        w, wb, ib = _weight_and_bits(m)
        nz = (w != 0).float()
        macs = float(nz.sum()) * sizes[name]
        memory = float((nz * wb).sum())
        bops = memory * ib * sizes[name]
        b = m.bias.detach() if m.bias is not None else None
        params = w.numel() + (b.numel() if b is not None else 0)
        params_nz = int(nz.sum()) + (int((b != 0).sum()) if b is not None else 0)
        row = {"layer": name, "type": type(m).__name__, "groups": m.groups, "positions": sizes[name],
               "weights": w.numel(), "weights_nonzero": int(nz.sum()), "weight_bits": float(wb.mean()),
               "input_bits": ib, "macs": macs, "bops": bops, "weight_memory_bits": memory}
        if _is_pq(m) and getattr(m, "enable_quantization", True):
            row["ebops"] = float(m.ebops(include_mask=bool(m.enable_pruning)))
        rows.append(row)
        total["macs"] += macs
        total["bops"] += bops
        total["weight_memory_bits"] += memory
        total["params"] += params
        total["params_nonzero"] += params_nz
    pq = any(_is_pq(m) for m in layers.values())
    if pq:
        from pquant.core.torch.layers import get_ebops

        total["ebops"] = float(get_ebops(view))
        total["ebops_conv"] = sum(r.get("ebops", 0.0) for r in rows)
    else:
        total["ebops"] = None
    return {"total": total, "layers": rows}
