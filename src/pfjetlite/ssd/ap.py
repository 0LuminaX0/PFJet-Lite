"""Average precision of jet detections: PF-Jet-SSD's evaluator, reproduced quirk for quirk, and a standard one.

Detections are (n, 5) [class, u, v, score, pT] and truth jets (m, 4) [class, u, v, pT], in image fractions (u along
eta, v along phi; boxes.to_uv). A detection is at the right place if
sqrt(du^2 + dv^2) <= max_distance, with dv taken around the phi circle; 0.1 is 34 cells in eta and 36 in phi.

`PFJetAP`, as in PF-Jet-SSD's jet-ssd-eval.py and utils.py:
* per event, every truth jet scans the detections from the highest score down and takes the first one of its class
  at the right place; that detection is flagged true and moved onto the jet, and it is *not* removed, so it can also
  take a later jet. A jet without a detection enters with score 0 and flag true;
* per class, the precision-recall curve of (flag, score) as scikit-learn 0.23's `precision_recall_curve` builds it;
* AP = (1/11) sum over recall r = 0, 0.1 ... 1 of the precision at the curve point whose recall is nearest r. The
  full-recall end point is set to precision 0 first, and a level r counts 0 if no point reaches r - 0.01 (or if the
  nearest point is that end point). P@R=.3 and P@R=.5 are the precisions at the nearest points, on the same arrays.

`StandardAP`: each truth jet can be found once (detections taken best first, each matched to the nearest free jet of
its class at the right place), and AP is the area under the precision envelope over all recall steps (Pascal VOC
2010+). Missed jets lower the recall.
"""
from __future__ import annotations

import numpy as np


def distance(u1, v1, u2, v2):
    dv = np.minimum((v1 - v2) % 1.0, (v2 - v1) % 1.0)
    return np.sqrt((u1 - u2) ** 2 + dv**2)


# ---- PF-Jet-SSD ------------------------------------------------------------------------------------------------------
def precision_recall_curve_sklearn023(y_true, y_score):
    """scikit-learn 0.23 `precision_recall_curve` (the curve stops where full recall is first reached)."""
    y_true, y_score = np.asarray(y_true, float), np.asarray(y_score, float)
    desc = np.argsort(y_score, kind="mergesort")[::-1]
    y_score, y_true = y_score[desc], y_true[desc]
    distinct = np.where(np.diff(y_score))[0]
    idx = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true)[idx]
    fps = 1 + idx - tps
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tps / (tps + fps)
        recall = tps / tps[-1]
    precision[np.isnan(precision)] = 0
    last = tps.searchsorted(tps[-1])
    sl = slice(last, None, -1)
    return np.r_[precision[sl], 1], np.r_[recall[sl], 0], y_score[idx][sl]


def _nearest(recall, value):
    if len(recall) < 2 or recall[1] < value - 0.01:
        return None
    return int(np.abs(recall - value).argmin())


def pfjet_ap(flags, scores) -> dict:
    precision, recall, _ = precision_recall_curve_sklearn023(flags, scores)
    recall[0], precision[0] = 1.0, 0.0
    ap = 0.0
    for r in [x / 10.0 for x in range(11)]:
        k = _nearest(recall, r)
        if k:  # index 0 (the end point) counts 0, as in the original
            ap += precision[k]
    at = {}
    for r in (0.3, 0.5):
        k = _nearest(recall, r)
        at[r] = float(precision[k]) if k is not None else float("nan")
    return {"ap": ap / 11.0, "p_at_r03": at[0.3], "p_at_r05": at[0.5]}


class PFJetAP:
    def __init__(self, names, max_distance: float = 0.1):
        self.names, self.max_distance = tuple(names), float(max_distance)  # names[0] is background
        self.rows: list[np.ndarray] = []

    def update(self, dets: np.ndarray, jets: np.ndarray) -> None:
        d = np.array(dets, np.float64).reshape(-1, 5)
        d = d[np.argsort(-d[:, 3], kind="stable")]
        rows = np.zeros((len(d), 3))  # class, score, flag
        rows[:, 0], rows[:, 1] = d[:, 0], d[:, 3]
        extra = []
        for c, u, v, _pt in np.asarray(jets, np.float64).reshape(-1, 4):
            for i in range(len(d)):
                if distance(u, v, d[i, 1], d[i, 2]) <= self.max_distance and d[i, 0] == c:
                    d[i, 1], d[i, 2] = u, v  # moved onto the jet; later jets compare against these coordinates
                    rows[i, 2] = 1
                    break
            else:
                extra.append((c, 0.0, 1.0))
        self.rows.append(rows)
        if extra:
            self.rows.append(np.array(extra, np.float64))

    def compute(self) -> dict:
        allr = np.concatenate(self.rows) if self.rows else np.zeros((0, 3))
        out = {}
        for c, name in enumerate(self.names[1:], start=1):
            r = allr[allr[:, 0] == c]
            res = pfjet_ap(r[:, 2], r[:, 1]) if len(r) and r[:, 2].any() else {"ap": float("nan"), "p_at_r03": float("nan"), "p_at_r05": float("nan")}
            for k, v in res.items():
                out[f"{k}_{name}"] = v
        out["map"] = float(np.nanmean([out[f"ap_{n}"] for n in self.names[1:]]))
        return out


# ---- standard ----------------------------------------------------------------------------------------------------
class StandardAP:
    def __init__(self, names, max_distance: float = 0.1):
        self.names, self.max_distance = tuple(names), float(max_distance)
        self.scores = {c: [] for c in range(1, len(names))}
        self.tp = {c: [] for c in range(1, len(names))}
        self.n_jets = {c: 0 for c in range(1, len(names))}

    def update(self, dets: np.ndarray, jets: np.ndarray) -> None:
        d = np.asarray(dets, np.float64).reshape(-1, 5)
        j = np.asarray(jets, np.float64).reshape(-1, 4)
        for c in self.scores:
            jc = j[j[:, 0] == c]
            self.n_jets[c] += len(jc)
            free = np.ones(len(jc), bool)
            dc = d[d[:, 0] == c]
            for row in dc[np.argsort(-dc[:, 3], kind="stable")]:
                hit = False
                if free.any():
                    dist = distance(jc[:, 1], jc[:, 2], row[1], row[2])
                    dist[~free] = np.inf
                    k = int(dist.argmin())
                    if dist[k] <= self.max_distance:
                        free[k], hit = False, True
                self.scores[c].append(row[3])
                self.tp[c].append(hit)

    def compute(self) -> dict:
        out = {}
        for c, name in enumerate(self.names[1:], start=1):
            s, tp, n = np.asarray(self.scores[c]), np.asarray(self.tp[c], float), self.n_jets[c]
            if n == 0:
                out[f"ap_{name}"], out[f"recall_{name}"] = float("nan"), float("nan")
                continue
            order = np.argsort(-s, kind="stable")
            ctp = np.cumsum(tp[order])
            recall = ctp / n
            precision = ctp / np.arange(1, len(ctp) + 1)
            mrec = np.r_[0.0, recall, 1.0]
            mpre = np.r_[1.0, precision, 0.0]
            mpre = np.maximum.accumulate(mpre[::-1])[::-1]
            steps = np.where(mrec[1:] != mrec[:-1])[0]
            out[f"ap_{name}"] = float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))
            out[f"recall_{name}"] = float(recall[-1]) if len(recall) else 0.0
        out["map"] = float(np.nanmean([out[f"ap_{n}"] for n in self.names[1:]]))
        return out
