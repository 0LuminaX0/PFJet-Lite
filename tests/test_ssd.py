"""The jet SSD: network size against the paper, prior geometry, coding and matching, NMS, loss,
PF-Jet-SSD's evaluator and its quirks, the standard AP, data and config, and an end-to-end resumable run."""
import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from pfjetlite.data import geometry as G
from pfjetlite.models.ssd_torch import WIDTHS_J, WIDTHS_P, DropBlock2d, JetSSD, count_ops_pfjet, inference_parameters
from pfjetlite.ssd.ap import PFJetAP, StandardAP, pfjet_ap, precision_recall_curve_sklearn023
from pfjetlite.ssd.boxes import (BOX_WH, cell_centres, decode, detect, encode, iou_same_size, match, match_batch, nms,
                              pool_out, priors)
from pfjetlite.ssd.config import load_ssd_config
from pfjetlite.ssd.loss import MultiBoxLoss

NAMES = ("bg", "top", "V", "H")


# ---- network ------------------------------------------------------------------------------------------------------
def test_pruned_network_has_the_papers_size_and_operations():
    """PFJet-SSD Table 2: 111,228 parameters and 1.095 G operations for the inference network."""
    m = JetSSD(WIDTHS_P)
    assert inference_parameters(m) == 111_228
    assert round(count_ops_pfjet(m) / 1e9, 3) == 1.095


def test_released_widths_network_size():
    m = JetSSD(WIDTHS_J)
    assert inference_parameters(m) == 1_044_227
    assert count_ops_pfjet(m) == 5_659_934_144


def test_outputs_grid1_in_eval_and_both_grids_in_training():
    m = JetSSD(WIDTHS_P)
    m.eval()
    loc, cls, reg = m(torch.zeros(1, 3, 340, 360))
    assert loc.shape == (1, 44 * 46, 2) and cls.shape == (1, 2024, 4) and reg.shape == (1, 2024, 1)
    m.train()
    loc, cls, reg = m(torch.zeros(2, 3, 340, 360))
    assert loc.shape == (2, 44 * 46 + 23 * 24, 2)
    assert len(priors()) == 2576 and len(priors((3,))) == 2024


def test_inference_modules_exclude_the_training_branch():
    m = JetSSD(WIDTHS_P)
    inf = {id(p) for mod in m.inference_modules().values() for p in mod.parameters()}
    aux = {id(p) for p in m.aux.parameters()}
    assert inf.isdisjoint(aux) and len(inf) + len(aux) == len(list(m.parameters()))


def test_dropblock_is_identity_in_eval_and_keeps_the_mean_in_training():
    d = DropBlock2d(0.1, 3)
    x = torch.ones(64, 1, 40, 40)
    assert torch.equal(d.eval()(x), x)
    y = d.train()(x)
    assert (y == 0).any() and abs(y.mean().item() - 1.0) < 0.02


def _sparse_batches(n=6, b=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.relu(torch.randn(b, 3, 48, 56, generator=g) - 1.5) * 5 for _ in range(n)]


def _eval_input_moments(model, bn, batches):
    """Per-channel mean and unbiased variance of `bn`'s input in eval mode, averaged over the batches."""
    seen = []
    h = bn.register_forward_hook(lambda m, i, o: seen.append(i[0].detach()))
    model.eval()
    with torch.no_grad():
        for x in batches:
            model(x)
    h.remove()
    return (torch.stack([x.mean((0, 2, 3)) for x in seen]).mean(0),
            torch.stack([x.var((0, 2, 3), correction=1) for x in seen]).mean(0))


def test_bn_statistics_from_training_miss_the_eval_inputs_and_recalibration_fixes_them():
    """The running statistics are collected with DropBlock on and used with it off."""
    from pfjetlite.ssd.bn import recalibrate_bn

    torch.manual_seed(0)
    m = JetSSD([8] * 11, dropblock=0.5)
    batches = _sparse_batches()
    m.train()
    with torch.no_grad():
        for _ in range(5):
            for x in batches:
                m(x)
    bn = m.backbone[2][1]  # the first depthwise BN, behind the stem's DropBlock
    _, var = _eval_input_moments(m, bn, batches)
    shift = ((bn.running_var - var).abs() / var).max()
    assert shift > 0.2  # the bug: training's statistics are not those of the eval inputs
    params = {k: v.clone() for k, v in m.named_parameters()}
    assert recalibrate_bn(m, batches, torch.device("cpu")) == 24
    mean, var = _eval_input_moments(m, bn, batches)
    assert ((bn.running_var - var).abs() / var).max() < 0.05 < shift
    assert torch.allclose(bn.running_mean, mean, atol=0.05 * float(var.sqrt().mean()))
    assert not m.training and all(b.momentum == 0.1 for b in m.modules() if isinstance(b, nn.BatchNorm2d))
    assert all(torch.equal(v, params[k]) for k, v in m.named_parameters())
    again = {k: v.clone() for k, v in m.state_dict().items()}
    recalibrate_bn(m, batches, torch.device("cpu"))
    assert all(torch.equal(v, again[k]) for k, v in m.state_dict().items())  # from scratch each time


def test_relu_variant_has_no_prelu():
    m = JetSSD(WIDTHS_P, act="relu")
    assert not any(isinstance(x, nn.PReLU) for x in m.modules())


# ---- geometry -----------------------------------------------------------------------------------------------------
def test_cell_centres_follow_the_average_pools():
    """Interior cells: the centre of mass of what three (four) pools average is 8n - 3 (16n - 7) input pixels."""
    assert pool_out(340, 3) == 44 and pool_out(360, 3) == 46 and pool_out(340, 4) == 23 and pool_out(360, 4) == 24
    np.testing.assert_allclose(cell_centres(340, 3), 8 * np.arange(44) - 3)
    np.testing.assert_allclose(cell_centres(360, 4), 16 * np.arange(24) - 7)
    pool = nn.AvgPool2d(2, stride=2, padding=1)
    ramp = (torch.arange(340.0) + 0.5)[None, None, :, None].expand(1, 1, 340, 8)
    ones = torch.ones_like(ramp)
    num, den = ramp, ones
    for _ in range(3):
        num, den = pool(num), pool(den)
    centroid = (num / den)[0, 0, :, 0].numpy()
    np.testing.assert_allclose(centroid[2:-2], (8 * np.arange(44) - 3)[2:-2], atol=1e-4)


def test_iou_of_equal_boxes_depends_on_the_offset():
    w, h = BOX_WH
    a = torch.tensor([[0.5, 0.5]])
    b = torch.tensor([[0.5, 0.5], [0.5 + w, 0.5], [0.5 + w / 2, 0.5]])
    np.testing.assert_allclose(iou_same_size(a, b)[0].numpy(), [1.0, 0.0, 1 / 3], atol=1e-6)


def test_encode_decode_round_trip():
    pri = priors()
    c = torch.rand(len(pri), 2)
    torch.testing.assert_close(decode(encode(c, pri), pri), c)


def test_match_forces_each_jets_best_prior_and_thresholds_the_rest():
    pri = priors((3,))
    gt = torch.tensor([[0.3, 0.6], [0.7, 0.2]])
    cls, loc, pt = match(gt, torch.tensor([1.0, 3.0]), torch.tensor([0.4, 0.9]), pri, threshold=0.5)
    ov = iou_same_size(gt, pri[:, :2])
    for j, c in enumerate((1, 3)):
        assert cls[ov[j].argmax()] == c
    assert ((cls > 0) == (ov.max(0).values >= 0.5)).all()
    hit = cls == 3
    torch.testing.assert_close(decode(loc[hit], pri[hit]), gt[1].expand(int(hit.sum()), 2))
    assert torch.all(pt[hit] == 0.9)
    assert (match(gt[:0], torch.zeros(0), torch.zeros(0), pri)[0] == 0).all()


def test_batched_match_equals_match_per_image():
    torch.manual_seed(3)
    pri = priors()
    jets = torch.full((6, 4, 4), -1.0)
    for b in range(6):
        n = b % 4 + (b == 5)  # 0 to 4 jets; image 5 has two jets on the same spot (a shared best prior)
        jets[b, :n] = torch.cat([torch.randint(1, 4, (n, 1)).float(), torch.rand(n, 2), torch.rand(n, 1)], 1)
    jets[5, 1, 1:3] = jets[5, 0, 1:3]
    cls, loc, pt = match_batch(jets, pri)
    for b in range(6):
        j = jets[b][jets[b, :, 0] >= 0]
        c, l, p = match(j[:, 1:3], j[:, 0], j[:, 3], pri)
        assert torch.equal(cls[b], c)
        pos = c > 0
        torch.testing.assert_close(loc[b][pos], l[pos])
        torch.testing.assert_close(pt[b][pos], p[pos])


def test_batched_detect_equals_greedy_nms_per_class():
    torch.manual_seed(0)
    pri = priors((3,))
    B, P = 3, len(pri)
    loc = torch.randn(B, P, 2) * 0.5
    cls = torch.randn(B, P, 4) * 3
    reg = torch.randn(B, P, 1)
    dets = detect(loc, cls, reg, pri, conf=0.3, nms_threshold=0.25, top_k=50)
    probs = cls.softmax(-1)
    centres = decode(loc, pri)
    for b in range(B):
        for c in range(1, 4):
            s = probs[b, :, c]
            idx = (s > 0.3).nonzero()[:, 0]
            ref = idx[nms(centres[b, idx], s[idx], 0.25, 50)]
            got = dets[b][dets[b][:, 0] == c]
            np.testing.assert_allclose(np.sort(got[:, 3]), np.sort(s[ref].numpy()), rtol=1e-6)
    assert all((np.diff(d[:, 3]) <= 0).all() for d in dets)


# ---- loss ---------------------------------------------------------------------------------------------------------
def test_loss_is_zero_for_perfect_offsets_and_mines_three_negatives_per_match():
    pri = priors()
    lf = MultiBoxLoss(pri)
    jets = torch.tensor([[[1, 0.3, 0.6, 0.5], [2, 0.7, 0.2, 0.8], [-1, -1, -1, -1]]], dtype=torch.float32)
    cls_t, loc_t, pt_t = lf.targets(jets, len(pri))
    torch.manual_seed(0)
    logits = torch.randn(1, len(pri), 4)
    out = lf(loc_t.clone(), logits, pt_t[..., None].clone(), jets)
    assert out["loc"].item() == 0 and out["reg"].item() == 0
    pos = cls_t > 0
    n = int(pos.sum())
    t = torch.nn.functional.one_hot(cls_t, 4).float() * 0.9 + 0.1 / 4
    per = torch.nn.functional.binary_cross_entropy_with_logits(logits, t, reduction="none").sum(-1)[0]
    neg = per.masked_fill(pos[0], -1).topk(3 * n).values.sum()
    assert out["cls"].item() == pytest.approx(((per[pos[0]].sum() + neg) / n).item(), rel=1e-5)
    scored = out["scored"]  # the cells the class term reads: the matches and the mined negatives (for distillation)
    assert scored.shape == cls_t.shape and not scored.requires_grad
    assert int(scored.sum()) == 4 * n and bool(scored[pos].all())
    assert set(per.masked_fill(pos[0], -1).topk(3 * n).indices.tolist()) == set(torch.nonzero(scored[0] & ~pos[0]).flatten().tolist())


def test_softmax_loss_is_smoothed_cross_entropy_with_the_same_mining():
    pri = priors()
    lf = MultiBoxLoss(pri, cls="softmax")
    jets = torch.tensor([[[1, 0.3, 0.6, 0.5], [3, 0.7, 0.2, 0.8]]], dtype=torch.float32)
    cls_t, loc_t, pt_t = lf.targets(jets, len(pri))
    torch.manual_seed(0)
    logits = torch.randn(1, len(pri), 4)
    out = lf(loc_t.clone(), logits, pt_t[..., None].clone(), jets)
    pos = cls_t > 0
    n = int(pos.sum())
    t = torch.nn.functional.one_hot(cls_t, 4).float() * 0.9 + 0.1 / 4
    per = -(t * logits.log_softmax(-1)).sum(-1)[0]
    neg = per.masked_fill(pos[0], -1).topk(3 * n).values.sum()
    assert out["cls"].item() == pytest.approx(((per[pos[0]].sum() + neg) / n).item(), rel=1e-5)
    with pytest.raises(ValueError, match="cls"):
        MultiBoxLoss(pri, cls="focal")


def test_loss_backpropagates_through_the_model():
    m = JetSSD(WIDTHS_P)
    lf = MultiBoxLoss(priors())
    jets = torch.tensor([[[3, 0.5, 0.5, 0.7], [3, 0.2, 0.9, 0.6], [-1] * 4, [-1] * 4]], dtype=torch.float32)
    out = lf(*m(torch.randn(1, 3, 340, 360)), jets)
    out["loss"].backward()
    assert m.backbone[0][0].weight.grad.abs().sum() > 0 and m.aux["head"].cls.weight.grad.abs().sum() > 0


# ---- PF-Jet-SSD's evaluator -----------------------------------------------------------------------------------------
def test_curve_is_scikit_learn_023s():
    p, r, thr = precision_recall_curve_sklearn023([0, 1, 1, 1, 0], [0.95, 0.9, 0.8, 0.0, 0.0])
    # sorted: .95(0) .9(1) .8(1) 0(1) 0(0); thresholds .95 .9 .8 0; tps 0 1 2 3, fps 1 1 1 2; full recall at 0
    np.testing.assert_allclose(p, [3 / 5, 2 / 3, 1 / 2, 0, 1])
    np.testing.assert_allclose(r, [1, 2 / 3, 1 / 3, 0, 0])
    np.testing.assert_allclose(thr, [0.0, 0.8, 0.9, 0.95])


def test_paper_ap_tops_out_at_ten_elevenths():
    """A perfect detector scores 10/11: the recall-1.0 level always lands on the end point, which counts 0."""
    flags = np.ones(10)
    scores = np.linspace(0.99, 0.5, 10)
    assert pfjet_ap(flags, scores)["ap"] == pytest.approx(10 / 11)
    assert pfjet_ap([1], [0.9])["ap"] == pytest.approx(1 / 11)  # one point: only recall 0 is reachable
    assert math.isnan(pfjet_ap([1], [0.9])["p_at_r03"])


def test_paper_matching_reuses_moved_detections():
    ap = PFJetAP(NAMES)
    # a detection 0.08 from jet 1 matches it and moves onto it; jet 2 is 0.17 from where the detection was, but only
    # 0.09 from where it moved, so the same detection takes jet 2 as well and jet 2 is not counted as missed
    ap.update(np.array([[1, 0.58, 0.5, 0.9, 0.0]]), np.array([[1, 0.5, 0.5, 0.0], [1, 0.41, 0.5, 0.0]]))
    rows = np.concatenate(ap.rows)
    assert rows.tolist() == [[1.0, 0.9, 1.0]]


def test_paper_matching_wraps_phi_and_needs_the_class():
    ap = PFJetAP(NAMES)
    ap.update(np.array([[2, 0.5, 0.98, 0.8, 0.0], [1, 0.3, 0.3, 0.7, 0.0]]),
              np.array([[2, 0.5, 0.01, 0.0], [3, 0.3, 0.3, 0.0]]))
    rows = np.concatenate(ap.rows)
    assert rows.tolist() == [[2.0, 0.8, 1.0], [1.0, 0.7, 0.0], [3.0, 0.0, 1.0]]


def test_standard_ap_matches_each_jet_once():
    std = StandardAP(NAMES)
    std.update(np.array([[1, 0.5, 0.5, 0.9, 0.0]]), np.array([[1, 0.5, 0.5, 0.0], [1, 0.45, 0.5, 0.0]]))
    out = std.compute()
    assert out["ap_top"] == pytest.approx(0.5) and out["recall_top"] == pytest.approx(0.5)
    perfect = StandardAP(NAMES)
    perfect.update(np.array([[3, 0.2, 0.2, 0.9, 0.0], [3, 0.7, 0.7, 0.8, 0.0]]), np.array([[3, 0.2, 0.2, 0], [3, 0.7, 0.7, 0]]))
    assert perfect.compute()["ap_H"] == pytest.approx(1.0)


# ---- config -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ov,match_", [(["data.top_w=both"], "top_w"), (["data.norm=channel_max"], "scale"),
                                       (["model.widths=[1,2,3]"], "widths"), (["data.pt_scale=nope"], "pt_scale"),
                                       (["detect.score=max"], "score"), (["loss.cls=focal"], "loss.cls"),
                                       (["run.select=val"], "run.select"),
                                       (["run.bn_recal_events=-1"], "bn_recal_events")])
def test_ssd_config_is_validated(ov, match_):
    with pytest.raises(ValueError, match=match_):
        load_ssd_config(None, ov)


def test_an_optional_list_of_numbers_loads():
    """`data.scale: list[float] | None` was read as a number (its annotation names float) and refused any list."""
    c = load_ssd_config(None, ["data.norm=channel_max", "data.scale=[1.0, 2.0, 3.0]"])
    assert c.data.scale == [1.0, 2.0, 3.0]
    with pytest.raises(TypeError, match="expected a list"):
        load_ssd_config(None, ["data.norm=channel_max", "data.scale=2.0"])


def test_shipped_ssd_configs_load():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs"
    names = sorted(p.stem for p in root.glob("*.yaml"))
    assert len(names) >= 16
    for name in names:  # every config loads, and its run is named after its file
        assert load_ssd_config(root / f"{name}.yaml").run.name == name
    p, j = load_ssd_config(root / "ssd-p-baseline.yaml"), load_ssd_config(root / "ssd-j-hw.yaml")
    assert p.model.widths == list(WIDTHS_P) and j.model.widths == list(WIDTHS_J)
    assert p.data.scheme == "dedup" and p.data.top_w == "keep" and p.data.repeat == 3 and p.optim.epochs == 100
    assert p.loss.cls == "sigmoid" and p.detect.score == "softmax" and p.run.select == "standard"
    assert p.run.bn_recal_events == 0 and j.run.bn_recal_events == 10000
    for factor in ("050", "035", "025", "015"):  # narrow P-hw: every width of P scaled and rounded
        c = load_ssd_config(root / f"ssd-p-hw-x{factor}.yaml")
        assert c.model.widths == [max(1, round(w * int(factor) / 100)) for w in WIDTHS_P], factor
        q = load_ssd_config(root / f"ssd-p-hw-x{factor}-q8-kd-j-fixed-e50.yaml")
        assert q.model.widths == c.model.widths and q.compress.enabled and q.optim.epochs == 50
        assert q.compress.init == f"ssd-p-hw-x{factor}/checkpoints/best.pt"
        assert q.distill.teacher == "ssd-j-hw/checkpoints/best.pt"


# ---- data (needs the prepared dataset) ------------------------------------------------------------------------------
@pytest.mark.data
def test_dataset_items_targets_and_flips(processed_dir):
    from pfjetlite.ssd.data import make_ssd_dataset

    ch = list(G.CHANNELS_ALL)
    keep = make_ssd_dataset(processed_dir, "dedup", "val", ch, limit=60, top_w="keep")
    drop = make_ssd_dataset(processed_dir, "dedup", "val", ch, limit=60, top_w="drop")
    n_keep = n_drop = 0
    for k in range(len(keep)):
        x, j = keep[k]
        assert x.shape == (3, 340, 360) and abs(float(x.mean())) < 1e-4 and abs(float(x.std()) - 1) < 1e-3
        n_keep += int((j[:, 0] > 0).sum())
        n_drop += int((drop[k][1][:, 0] > 0).sum())
        assert ((j[:, 1:3][j[:, 0] > 0] > 0) & (j[:, 1:3][j[:, 0] > 0] < 1)).all()
    assert n_keep > n_drop  # the W labels inside tops are kept
    rep = make_ssd_dataset(processed_dir, "dedup", "val", ch, limit=10, repeat=3, augment=True, seed=1)
    part = rep.datasets[0]
    assert len(part) == 3 * len(part.indices)
    for k in range(len(part)):
        ev = part.event(k)
        base = part.store.event(int(part.indices[k % len(part.indices)]))
        flip_eta = ev.labels[:, 1] == G.N_ETA - 1 - base.labels[:, 1]
        flip_phi = ev.labels[:, 2] == G.N_PHI - 1 - base.labels[:, 2]
        assert (flip_eta | (ev.labels[:, 1] == base.labels[:, 1])).all()
        assert (flip_phi | (ev.labels[:, 2] == base.labels[:, 2])).all()
        np.testing.assert_array_equal(part.event(k).labels, ev.labels)  # deterministic


# ---- end to end -----------------------------------------------------------------------------------------------------
@pytest.mark.data
@pytest.mark.slow
def test_ssd_training_runs_and_resumes_bit_identically(processed_dir, tmp_path):
    from pfjetlite.ssd.train import fit_ssd

    ov = ["data.train_limit=12", "data.val_limit=8", "data.workers=0", "data.warm_cache=false", "data.repeat=1",
          "optim.epochs=2", "optim.batch_size=4", "optim.milestones=[1]", "run.device=cpu", "run.amp=fp32",
          "run.log_every=0", f"data.root={processed_dir.as_posix()}", "model.widths=[8,8,8,8,8,8,8,8,8,8,8]"]
    cfg = load_ssd_config(None, ov)
    full = fit_ssd(cfg, tmp_path / "full", log=lambda s: None)
    assert full["complete"] and (tmp_path / "full" / "checkpoints" / "best.pt").exists()
    rec = full["final"]
    assert {"val_map", "val_map_std", "val_ap", "train_loss", "val_loss"} <= set(rec)
    from pfjetlite.ssd.data import make_ssd_dataset

    d = cfg.data  # every training event of the run (fewer than run.bn_recal_events)
    assert rec["bn_recal_events"] == len(make_ssd_dataset(processed_dir, d.scheme, "train", d.channels, 12, cfg.run.seed))
    fit_ssd(cfg, tmp_path / "half", log=lambda s: None, max_epochs_this_job=1)
    fit_ssd(cfg, tmp_path / "half", resume=True, log=lambda s: None)
    a = torch.load(tmp_path / "full" / "checkpoints" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "half" / "checkpoints" / "last.pt", weights_only=False)["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("select,key", [("pfjet", "val_map"), ("standard", "val_map_std")])
def test_best_checkpoint_follows_the_selected_ap(processed_dir, tmp_path, select, key):
    from pfjetlite.ssd.train import fit_ssd

    ov = ["data.train_limit=12", "data.val_limit=16", "data.workers=0", "data.warm_cache=false", "data.repeat=1",
          "optim.epochs=3", "optim.batch_size=4", "optim.milestones=[2]", "run.device=cpu", "run.amp=fp32",
          "run.log_every=0", f"data.root={processed_dir.as_posix()}", "model.widths=[8,8,8,8,8,8,8,8,8,8,8]",
          "loss.cls=softmax", f"run.select={select}", "run.save_every_epoch=true"]
    out = fit_ssd(load_ssd_config(None, ov), tmp_path, log=lambda s: None)
    hist = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    best = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=False)
    assert best["epoch"] == int(np.argmax([h[key] for h in hist])) and out["selected_on"] == select
    assert out["best_val_map"] == max(h[key] for h in hist)
    assert len(list((tmp_path / "checkpoints").glob("epoch_*.pt"))) == 3


def test_an_exported_ssd_run_loads_back_as_the_same_model_without_machine_details(tmp_path, fake_ssd_run):
    import importlib.util
    from pathlib import Path

    from pfjetlite.ssd.export import export_ssd_run, load_exported_ssd
    from pfjetlite.ssd.train import build_ssd

    cfg = load_ssd_config(None, ["model.widths=[8,8,8,8,8,8,8,8,8,8,8]", "model.act=relu"])
    torch.manual_seed(0)
    model = build_ssd(cfg).eval()
    with torch.no_grad():  # statistics away from their initial values, as after training or recalibration
        for bn in (m for m in model.modules() if isinstance(m, nn.BatchNorm2d)):
            bn.running_var.uniform_(0.5, 2.0)
    run = fake_ssd_run(tmp_path / "ssd-p-x", cfg, model, "last-bn", {"bn_recal": {"from": "last.pt", "events": 9}},
                       eval_map=0.75)
    out = export_ssd_run(run, tmp_path / "results" / "ssd-p-x", "abc1234", checkpoint="last-bn")

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "config.yaml", "metrics.jsonl", "model.pt", "plots/results.png", "provenance.json", "summary.json"]
    for p in out.rglob("*"):  # no host, no machine path
        if p.suffix in (".yaml", ".json", ".jsonl"):
            assert "someone" not in p.read_text() and "node-17" not in p.read_text(), p
    pkg = torch.load(out / "model.pt", weights_only=True)
    assert "optimizer" not in pkg and pkg["commit"] == "abc1234" and pkg["checkpoint"] == "last-bn"
    assert pkg["val_map_std"] == 0.75 and pkg["bn_recal"]["events"] == 9
    assert pkg["config"]["data"]["root"] == "data/processed/jet_ssd_v1"

    loaded, lcfg, info = load_exported_ssd(out)
    assert not loaded.training and lcfg.model.act == "relu" and info["epoch"] == 3
    x = torch.rand(2, 3, 64, 72)
    for a, b in zip(model(x), loaded(x)):
        assert torch.equal(a, b)

    spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    assert ev.checkpoint_path(out, "best") == out / "model.pt"  # scripts/evaluate.py runs on the package
    assert ev.checkpoint_path(run, "last-bn") == run / "checkpoints" / "last-bn.pt"


@pytest.mark.parametrize("init", ["/cluster/someone/proj/runs/ssd-p-hw/checkpoints/best.pt",
                                  "E:\\someone\\ssd-p-hw\\checkpoints\\best.pt"])
def test_an_exported_ssd_run_names_its_start_checkpoint_without_the_machine_path(tmp_path, fake_ssd_run, init):
    from pfjetlite.ssd.export import export_ssd_run
    from pfjetlite.ssd.train import build_ssd

    cfg = load_ssd_config(None, ["model.widths=[8,8,8,8,8,8,8,8,8,8,8]"])
    run = fake_ssd_run(tmp_path / "r", cfg, build_ssd(cfg))
    prov = json.loads((run / "provenance.json").read_text())
    prov["model"] = {"cost_at_start": {"params": 1}, "init": init}  # as fit_ssd writes it: the resolved path
    (run / "provenance.json").write_text(json.dumps(prov))
    out = export_ssd_run(run, tmp_path / "out", "abc1234", checkpoint=None)
    assert json.loads((out / "provenance.json").read_text())["model"] == {
        "cost_at_start": {"params": 1}, "init": "ssd-p-hw/checkpoints/best.pt"}


def test_an_unfinished_ssd_run_is_not_exported(tmp_path, fake_ssd_run):
    from pfjetlite.ssd.export import export_ssd_run
    from pfjetlite.ssd.train import build_ssd

    cfg = load_ssd_config(None, ["model.widths=[8,8,8,8,8,8,8,8,8,8,8]"])
    run = fake_ssd_run(tmp_path / "r", cfg, build_ssd(cfg))
    (run / "summary.json").write_text(json.dumps({"complete": False}))
    with pytest.raises(ValueError, match="not finished"):
        export_ssd_run(run, tmp_path / "out", "abc1234")
