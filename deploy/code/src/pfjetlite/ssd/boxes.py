"""Prior boxes, centre coding, matching, NMS and detection for the jet SSD.

Coordinates are image fractions: u = (eta_bin + 0.5) / 340, v = (phi_bin + 0.5) / 360, so a cell's centre is at its
middle. Every jet and every prior is a box of the same size, 46 x 46 cells (Jet-SSD's `object_size`), so only the
centre is coded (2 offsets per prior). IoU between two such boxes depends only on the centre offset.

Prior centres follow the network's geometry instead of PF-Jet-SSD's `steps` (which put grid 1's last centre at 102%
of the image): a 2x2 average pool with stride 2 and padding 1 makes cell n out of cells 2n - 1 and 2n of the level
below, so its centre is c_L(n) = (c_{L-1}(2n - 1) + c_{L-1}(2n)) / 2 with c_0(i) = i + 0.5 (padding cells continue
the lattice). That gives 8n - 3 after three pools (grid 1) and 16n - 7 after four (grid 2), in input pixels.
"""
from __future__ import annotations

import numpy as np
import torch

from pfjetlite.data import geometry as G

OBJECT_SIZE = 46  # cells, Jet-SSD ssd-config.yml
BOX_WH = (OBJECT_SIZE / G.N_ETA, OBJECT_SIZE / G.N_PHI)
VARIANCE = 0.1


def pool_out(n: int, levels: int) -> int:
    """Length after `levels` 2x2 average pools with stride 2 and padding 1."""
    for _ in range(levels):
        n = n // 2 + 1
    return n


def cell_centres(n_in: int, levels: int) -> np.ndarray:
    """Centres, in input pixels, of the cells after `levels` pools (see the module docstring)."""
    c = np.arange(n_in) + 0.5
    for _ in range(levels):
        n_out = len(c) // 2 + 1
        k = np.arange(n_out)
        left, right = 2 * k - 1, 2 * k
        # the padded cell at index -1 (or n) sits one pixel outside: extrapolate the pitch
        pitch = c[1] - c[0]
        cl = np.where(left >= 0, c[np.clip(left, 0, len(c) - 1)], c[0] - pitch)
        cr = np.where(right < len(c), c[np.clip(right, 0, len(c) - 1)], c[-1] + pitch)
        c = (cl + cr) / 2
    return c


GRID_LEVELS = (3, 4)  # grid 1 (inference) after three pools, grid 2 (training only) after four


def priors(levels=GRID_LEVELS) -> torch.Tensor:
    """(P, 4) [u, v, w, h] for the grids in `levels`, each in row-major order (eta rows, phi columns), concatenated."""
    out = []
    for L in levels:
        u = cell_centres(G.N_ETA, L) / G.N_ETA
        v = cell_centres(G.N_PHI, L) / G.N_PHI
        uu, vv = np.meshgrid(u, v, indexing="ij")
        p = np.stack([uu.ravel(), vv.ravel(), np.full(uu.size, BOX_WH[0]), np.full(uu.size, BOX_WH[1])], 1)
        out.append(p)
    return torch.tensor(np.concatenate(out), dtype=torch.float32)


def to_uv(eta_bin, phi_bin):
    return (np.asarray(eta_bin, np.float32) + 0.5) / G.N_ETA, (np.asarray(phi_bin, np.float32) + 0.5) / G.N_PHI


def iou_same_size(a: torch.Tensor, b: torch.Tensor, wh=BOX_WH) -> torch.Tensor:
    """IoU of every pair of equal-size boxes with centres a (A, 2) and b (B, 2): (A, B)."""
    w, h = wh
    du = (a[:, None, 0] - b[None, :, 0]).abs()
    dv = (a[:, None, 1] - b[None, :, 1]).abs()
    inter = (w - du).clamp_min(0) * (h - dv).clamp_min(0)
    return inter / (2 * w * h - inter)


def encode(centres: torch.Tensor, pri: torch.Tensor, variance: float = VARIANCE) -> torch.Tensor:
    return (centres - pri[..., :2]) / (variance * pri[..., 2:])


def decode(loc: torch.Tensor, pri: torch.Tensor, variance: float = VARIANCE) -> torch.Tensor:
    return pri[..., :2] + loc * variance * pri[..., 2:]


def match(gt_uv: torch.Tensor, gt_cls: torch.Tensor, gt_pt: torch.Tensor, pri: torch.Tensor, threshold: float = 0.5,
          variance: float = VARIANCE):
    """SSD matching: each prior takes its best-overlapping jet if IoU >= threshold, and each jet always takes its best
    prior. Returns per prior: class (0 = background), coded centre offset (P, 2), pT target (P,)."""
    P = len(pri)
    if len(gt_uv) == 0:
        return (torch.zeros(P, dtype=torch.long, device=pri.device), torch.zeros(P, 2, device=pri.device),
                torch.zeros(P, device=pri.device))
    ov = iou_same_size(gt_uv, pri[:, :2])  # (J, P)
    best_prior = ov.argmax(1)  # (J,)
    best_ov, best_gt = ov.max(0)  # (P,)
    best_ov[best_prior] = 2.0  # forced matches survive the threshold
    for j, p in enumerate(best_prior.tolist()):
        best_gt[p] = j
    cls = gt_cls[best_gt].long()
    cls[best_ov < threshold] = 0
    loc = encode(gt_uv[best_gt], pri, variance)
    return cls, loc, gt_pt[best_gt]


def match_batch(jets: torch.Tensor, pri: torch.Tensor, threshold: float = 0.5, variance: float = VARIANCE):
    """`match` for a batch of padded jets (B, J, 4) [class, u, v, pT] (class < 0 = padding), in one pass; equal to
    `match` per image (tests/test_ssd.py). Returns class (B, P), coded offset (B, P, 2), pT (B, P)."""
    B, J, _ = jets.shape
    valid = jets[..., 0] >= 0  # (B, J)
    w, h = BOX_WH
    du = (jets[..., None, 1] - pri[None, None, :, 0]).abs()
    dv = (jets[..., None, 2] - pri[None, None, :, 1]).abs()
    inter = (w - du).clamp_min(0) * (h - dv).clamp_min(0)
    ov = (inter / (2 * w * h - inter)).masked_fill(~valid[..., None], -1.0)  # (B, J, P)
    best_prior = ov.argmax(2)  # (B, J)
    best_ov, best_gt = ov.max(1)  # (B, P)
    rows = torch.arange(B, device=jets.device)
    for j in range(J):  # in jet order, so a later jet wins a shared best prior, as in `match`
        r, p = rows[valid[:, j]], best_prior[valid[:, j], j]
        best_ov[r, p] = 2.0
        best_gt[r, p] = j
    g = torch.gather(jets, 1, best_gt[..., None].expand(B, -1, 4))  # (B, P, 4)
    cls = g[..., 0].long()
    cls[best_ov < threshold] = 0
    return cls, encode(g[..., 1:3], pri, variance), g[..., 3]


def nms(uv: torch.Tensor, scores: torch.Tensor, threshold: float = 0.25, top_k: int = 100) -> torch.Tensor:
    """Greedy NMS over equal-size boxes: keep the best, drop those with IoU > threshold, repeat; only the `top_k`
    highest-scoring candidates are considered (PF-Jet-SSD's `nms`). Returns kept indices, best first."""
    order = scores.argsort(descending=True)[:top_k]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        order = rest[iou_same_size(uv[i][None], uv[rest])[0] <= threshold]
    return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long, device=uv.device)


@torch.no_grad()
def detect(loc: torch.Tensor, cls: torch.Tensor, reg: torch.Tensor, pri: torch.Tensor, conf: float = 0.01,
           nms_threshold: float = 0.25, top_k: int = 100, score: str = "softmax", variance: float = VARIANCE):
    """Per image: an array of detections (n, 5) [class, u, v, score, pT], best first. Classes are scored with a
    softmax as in PF-Jet-SSD's `Detect` (`score="sigmoid"` matches the training loss instead); per class, the
    `top_k` best scores above `conf` go through greedy NMS. Batched over images and classes on the model's device;
    equal to `nms` per (image, class) (tests/test_ssd.py)."""
    probs = cls.float().softmax(-1) if score == "softmax" else cls.float().sigmoid()
    centres = decode(loc.float(), pri, variance)  # (B, P, 2)
    B, P, C = probs.shape
    k = min(top_k, P)
    s, idx = probs[..., 1:].transpose(1, 2).topk(k, dim=-1)  # (B, C-1, k), best first
    uv = torch.gather(centres[:, None].expand(B, C - 1, P, 2), 2, idx[..., None].expand(B, C - 1, k, 2))
    pt = torch.gather(reg.float()[..., 0][:, None].expand(B, C - 1, P), 2, idx)
    w, h = BOX_WH
    du = (uv[..., :, None, 0] - uv[..., None, :, 0]).abs()
    dv = (uv[..., :, None, 1] - uv[..., None, :, 1]).abs()
    inter = (w - du).clamp_min(0) * (h - dv).clamp_min(0)
    over = inter / (2 * w * h - inter) > nms_threshold  # (B, C-1, k, k)
    keep = s > conf
    later = torch.ones(k, k, dtype=torch.bool, device=s.device).triu(1)
    for i in range(k):  # a kept box suppresses the later (lower-scored) boxes it overlaps
        keep &= ~(keep[..., i : i + 1] & over[..., i, :] & later[i])
    c = torch.arange(1, C, device=s.device, dtype=torch.float32)[None, :, None].expand(B, C - 1, k)
    rows = torch.stack([c, uv[..., 0], uv[..., 1], s, pt], -1)  # (B, C-1, k, 5)
    out = []
    for b in range(B):
        det = rows[b][keep[b]]
        out.append(det[det[:, 3].argsort(descending=True)].cpu().numpy())
    return out
