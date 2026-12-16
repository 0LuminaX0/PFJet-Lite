"""Charts of an SSD run from its metrics.jsonl, in <run>/plots/: one PNG per curve and results.png with all of them."""
from __future__ import annotations

import math
from pathlib import Path

from pfjetlite.train.plots import INK, _curve, _figure, read_metrics


def ssd_curves():
    """(file stem, title, y label, [(series label, getter)], log y)."""
    ap = lambda key: lambda r: r["val_ap"][key]  # noqa: E731
    return [
        ("loss", "Loss (offsets + classes + pT)", "loss",
         [("train", lambda r: r["train_loss"]), ("val (grid 1)", lambda r: r["val_loss"])], False),
        ("loss_parts", "Validation loss parts", "loss",
         [("offsets", lambda r: r["val_loc"]), ("classes", lambda r: r["val_cls"]), ("pT", lambda r: r["val_reg"])], True),
        ("ap", "AP per class (PF-Jet-SSD's evaluator)", "AP",
         [("top", ap("ap_top")), ("W/Z", ap("ap_V")), ("H", ap("ap_H"))], False),
        ("map", "mAP: PF-Jet-SSD's vs standard", "mAP",
         [("PF-Jet-SSD", lambda r: r["val_map"]), ("standard", lambda r: r["val_map_std"])], False),
        ("detections", "Detections per event (validation)", "detections", [("all classes", lambda r: r["val_detections_per_event"])], True),
        ("lr", "Learning rate", "lr", [("lr", lambda r: r["lr"])], True),
        ("speed", "Training throughput", "images / s", [("train", lambda r: r["train_img_per_s"])], False),
    ]


def plot_ssd_run(run_dir: str | Path) -> list[Path]:
    run_dir = Path(run_dir)
    recs = read_metrics(run_dir)
    if not recs:
        return []
    out = run_dir / "plots"
    out.mkdir(exist_ok=True)
    written, panels = [], []
    for spec in ssd_curves():
        fig = _figure(6.4, 3.8)
        if _curve(fig.add_subplot(), recs, spec, None):
            written.append(out / f"{spec[0]}.png")
            fig.savefig(written[-1])
            panels.append(spec)
    if panels:
        cols = 4
        rows = math.ceil(len(panels) / cols)
        fig = _figure(4.2 * cols, 3.0 * rows)
        maps = [r["val_map"] for r in recs if "val_map" in r]
        head = f"{run_dir.name}: {len(recs)} epochs" + (f", best val mAP {max(maps):.3f}" if maps else "")
        fig.suptitle(head, x=0.01, ha="left", fontsize=13, color=INK)
        for k, spec in enumerate(panels):
            _curve(fig.add_subplot(rows, cols, k + 1), recs, spec, None, compact=True)
        written.append(out / "results.png")
        fig.savefig(written[-1])
    return written
