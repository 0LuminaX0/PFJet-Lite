"""Chart helpers for training curves read from a run's metrics.jsonl (used by pfjetlite.ssd.plots)."""
from __future__ import annotations

import json
import math
from pathlib import Path

# Light-mode palette: chart surface, text inks, recessive grid, categorical slots in fixed order.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def read_metrics(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _series(recs, getter):
    xs, ys = [], []
    for r in recs:
        try:
            v = getter(r)
        except (KeyError, TypeError):
            v = None
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            xs.append(r["epoch"] + 1)
            ys.append(float(v))
    return xs, ys


def _style(ax, title, ylabel, subtitle=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    ax.set_xlabel("epoch", fontsize=9, color=INK_2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _curve(ax, recs, spec, best_epoch, compact=False):
    _, title, ylabel, series, log = spec
    drawn = []
    for k, (label, getter) in enumerate(series):
        xs, ys = _series(recs, getter)
        if not xs:
            continue
        ax.plot(xs, ys, color=SERIES[k % len(SERIES)], linewidth=2, marker="o" if len(xs) <= 30 else None,
                markersize=4, label=f"{label}: last {ys[-1]:.4g}", solid_capstyle="round")
        drawn.append(ys)
    if not drawn:
        return False
    if log:
        ax.set_yscale("log")
    if best_epoch is not None:
        ax.axvline(best_epoch, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    subtitle = None
    if len(drawn) == 1:  # a single series: no legend box; the subtitle carries the numbers
        ys = drawn[0]
        subtitle = f"last {ys[-1]:.4g}" if compact else f"last {ys[-1]:.4g}   min {min(ys):.4g}   max {max(ys):.4g}"
    else:
        # below the axes, in one row: a legend inside the plot can cover the curves
        ax.legend(fontsize=7 if compact else 8, frameon=False, labelcolor=INK, loc="upper left",
                  bbox_to_anchor=(0, -0.2 if compact else -0.17), ncol=len(drawn), handlelength=1.5, columnspacing=1.2)
    if best_epoch is not None and not compact:  # the results page says it once, in its title
        subtitle = (subtitle + "   " if subtitle else "") + f"dashed: best epoch ({best_epoch})"
    _style(ax, title, ylabel, subtitle)
    return True


def _figure(w, h):
    from matplotlib.figure import Figure  # no pyplot: no global state, no display backend

    return Figure(figsize=(w, h), dpi=110, facecolor=SURFACE, layout="constrained")
