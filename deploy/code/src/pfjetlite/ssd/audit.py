"""Average precision with each choice of PF-Jet-SSD's evaluator switchable on its own.

Three independent choices, each with PF-Jet-SSD's option first and the standard one last:

* `match`: "pfjet" - every truth jet takes the best-scored detection of its class at the right place, and that
  detection stays available for later jets (one detection can count for several jets); "once" - detections taken
  best first, each matched to the nearest still-free jet of its class, so each jet and each detection counts once.
* `missed`: "score0" - a truth jet without a detection enters the curve as a true positive with score 0, so the
  recall always reaches 1 and its denominator is the number of true rows, not of jets; "recall" - missed jets only
  lower the recall (denominator: all truth jets of the class).
* `summary`: "pfjet11" - their 11-level nearest-point AP (no interpolation, the recall-1 level never
  counts, so at most 10/11); "voc11" - 11-level interpolated AP (Pascal VOC 2007); "area" - the area under the
  interpolated precision over all recall steps (Pascal VOC 2010+).

`APVariant("pfjet", "score0", "pfjet11")` equals `ap.PFJetAP` and `APVariant("once", "recall", "area")` equals
`ap.StandardAP` (tests/test_ssd_audit.py), so every other combination changes exactly the choices it names.
"""
from __future__ import annotations

import itertools

import numpy as np

from .ap import _nearest, distance

MATCH = ("pfjet", "once")
MISSED = ("score0", "recall")
SUMMARY = ("pfjet11", "voc11", "area")
THEIRS = ("pfjet", "score0", "pfjet11")
STANDARD = ("once", "recall", "area")


def variants() -> list[tuple[str, str, str]]:
    return list(itertools.product(MATCH, MISSED, SUMMARY))


def variant_name(v) -> str:
    return "+".join(v)


def match_event(dets: np.ndarray, jets: np.ndarray, match: str, max_distance: float):
    """Rows (class, score, flag) in the order the reference evaluators build them, and the classes of missed jets."""
    d = np.array(dets, np.float64).reshape(-1, 5)
    j = np.asarray(jets, np.float64).reshape(-1, 4)
    if match == "pfjet":
        d = d[np.argsort(-d[:, 3], kind="stable")]
        rows = np.zeros((len(d), 3))
        rows[:, 0], rows[:, 1] = d[:, 0], d[:, 3]
        missed = []
        for c, u, v, _pt in j:
            for i in range(len(d)):
                if distance(u, v, d[i, 1], d[i, 2]) <= max_distance and d[i, 0] == c:
                    d[i, 1], d[i, 2] = u, v  # moved onto the jet, as in their code
                    rows[i, 2] = 1
                    break
            else:
                missed.append(c)
        return rows, missed
    if match != "once":
        raise ValueError(f"match must be one of {MATCH}")
    rows, missed = [], []
    for c in np.unique(np.r_[d[:, 0], j[:, 0]]):
        jc = j[j[:, 0] == c]
        free = np.ones(len(jc), bool)
        dc = d[d[:, 0] == c]
        for row in dc[np.argsort(-dc[:, 3], kind="stable")]:
            hit = False
            if free.any():
                dist = distance(jc[:, 1], jc[:, 2], row[1], row[2])
                dist[~free] = np.inf
                k = int(dist.argmin())
                if dist[k] <= max_distance:
                    free[k], hit = False, True
            rows.append((c, row[3], float(hit)))
        missed += [c] * int(free.sum())
    return np.array(rows, np.float64).reshape(-1, 3), missed


def _grouped_curve(flags, scores, positives):
    """scikit-learn 0.23's curve (thresholds at distinct scores, stopped at the first full-recall point), with the
    recall taken over `positives`; points from the highest recall down, then (recall 0, precision 1)."""
    flags, scores = np.asarray(flags, float), np.asarray(scores, float)
    desc = np.argsort(scores, kind="mergesort")[::-1]
    scores, flags = scores[desc], flags[desc]
    idx = np.r_[np.where(np.diff(scores))[0], flags.size - 1]
    tps = np.cumsum(flags)[idx]
    fps = 1 + idx - tps
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tps / (tps + fps)
    precision[np.isnan(precision)] = 0
    recall = tps / positives
    sl = slice(tps.searchsorted(tps[-1]), None, -1)
    return np.r_[precision[sl], 1], np.r_[recall[sl], 0]


def _ranked_curve(flags, scores, positives):
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    ctp = np.cumsum(np.asarray(flags, float)[order])
    return ctp / positives, ctp / np.arange(1, len(ctp) + 1)


def summarise(flags, scores, positives: float, summary: str) -> float:
    if positives <= 0:
        return float("nan")
    if len(flags) == 0 or not np.any(flags):  # jets but no correct detection
        return 0.0
    if summary == "pfjet11":
        precision, recall = _grouped_curve(flags, scores, positives)
        recall[0], precision[0] = 1.0, 0.0  # their end point
        return float(sum(precision[k] for r in np.arange(11) / 10 if (k := _nearest(recall, r))) / 11)
    recall, precision = _ranked_curve(flags, scores, positives)
    if summary == "voc11":
        return float(np.mean([precision[recall >= r].max() if (recall >= r).any() else 0.0 for r in np.arange(11) / 10]))
    if summary == "area":
        mrec, mpre = np.r_[0.0, recall, 1.0], np.r_[1.0, precision, 0.0]
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        steps = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))
    raise ValueError(f"summary must be one of {SUMMARY}")


class APVariant:
    """Accumulates events like ap.PFJetAP / ap.StandardAP; `compute` gives AP per class and their mean."""

    def __init__(self, names, match="once", missed="recall", summary="area", max_distance: float = 0.1):
        if match not in MATCH or missed not in MISSED or summary not in SUMMARY:
            raise ValueError(f"unknown variant {(match, missed, summary)}")
        self.names, self.max_distance = tuple(names), float(max_distance)
        self.match, self.missed, self.summary = match, missed, summary
        self.rows: list[np.ndarray] = []
        self.n_jets = np.zeros(len(self.names))

    def update(self, dets: np.ndarray, jets: np.ndarray) -> None:
        rows, missed = match_event(dets, jets, self.match, self.max_distance)
        self.rows.append(rows)
        if self.missed == "score0" and missed:
            self.rows.append(np.array([(c, 0.0, 1.0) for c in missed], np.float64))
        for c in np.asarray(jets, np.float64).reshape(-1, 4)[:, 0]:
            self.n_jets[int(c)] += 1

    def compute(self) -> dict:
        allr = np.concatenate(self.rows) if self.rows else np.zeros((0, 3))
        out = {}
        for c, name in enumerate(self.names[1:], start=1):
            r = allr[allr[:, 0] == c]
            positives = r[:, 2].sum() if self.missed == "score0" else self.n_jets[c]
            out[f"ap_{name}"] = summarise(r[:, 2], r[:, 1], positives, self.summary)
        out["map"] = float(np.nanmean([out[f"ap_{n}"] for n in self.names[1:]]))
        return out


def all_variants(names, events, max_distance: float = 0.1) -> dict:
    """{variant name: compute()} for every combination, over an iterable of (dets, jets) pairs."""
    acc = {v: APVariant(names, *v, max_distance=max_distance) for v in variants()}
    for dets, jets in events:
        for a in acc.values():
            a.update(dets, jets)
    return {variant_name(v): a.compute() for v, a in acc.items()}
