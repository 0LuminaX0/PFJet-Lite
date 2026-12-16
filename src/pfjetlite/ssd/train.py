"""Training of the jet SSD, in float or compressed with PQuantML (`compress.enabled`), resumable: atomic
checkpoints/last.pt every epoch, best.pt by validation mAP (run.select: PF-Jet-SSD's AP or the standard AP),
metrics.jsonl, provenance.json.

A compressed run starts from a float checkpoint (`compress.init`), converts the inference path (models.ssd_pq), and
follows PQuantML's stages (pretraining, main, fine-tuning: `train_model`'s hook order). It runs in fp32, logs
the cost (BOPs, EBOPs) and every data lane's bits per epoch, and at the end stores `checkpoints/final.pt`: best.pt after
`apply_final_compression`, evaluated once more on val."""
from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from pfjetlite.data.geometry import class_names
from pfjetlite.models.ssd_torch import JetSSD, count_ops_pfjet, inference_parameters
from pfjetlite.train.loop import ROOT, provenance, seed_everything

from .ap import PFJetAP, StandardAP
from .boxes import GRID_LEVELS, detect, priors
from .bn import recalibrate_bn
from .config import SSDConfig, pt_scale_value, ssd_config_from_dict
from .data import make_ssd_dataset
from .loss import MultiBoxLoss

NAMES = class_names("top_v_h")  # bg, top, V, H


def build_ssd(cfg: SSDConfig) -> JetSSD:
    m = cfg.model
    return JetSSD(m.widths, len(cfg.data.channels), m.n_classes, m.act, m.l2norm, m.attention, m.dropblock, m.aux)


def resolve_run_path(path: str, cfg: SSDConfig, run_dir: Path | None, what: str = "compress.init") -> Path:
    """A checkpoint path as given if absolute; else next to the run directory (the folder that holds the runs, normally
    runs/), else under the repository (e.g. checkpoints/<run>/model.pt)."""
    p = Path(path)
    if p.is_absolute():
        return p
    for base in ([run_dir.parent] if run_dir is not None else []) + [ROOT / cfg.run.out_dir, ROOT]:
        if (base / p).exists():
            return base / p
    raise FileNotFoundError(f"{what} {p} not found next to {run_dir} nor under {ROOT}")


def resolve_init(cfg: SSDConfig, run_dir: Path | None) -> Path:
    return resolve_run_path(cfg.compress.init, cfg, run_dir, "compress.init")


def build_distiller(cfg: SSDConfig, device, run_dir: Path | None = None, log=print):
    """The teacher of `distill.teacher` in an SSDDistiller, or None. The teacher must read the student's input (same
    scaling and channels): the batch is normalised once, on the CPU, for both."""
    k = cfg.distill
    if k.teacher is None:
        return None
    from .distill import SSDDistiller

    path = resolve_run_path(k.teacher, cfg, run_dir, "distill.teacher")
    teacher, tcfg = load_ssd_checkpoint(path, device)
    diff = {f: (getattr(tcfg.data, f), getattr(cfg.data, f)) for f in ("norm", "scale", "channels")
            if getattr(tcfg.data, f) != getattr(cfg.data, f)}
    if diff:
        raise ValueError(f"distill.teacher {path} reads another input than this run: {diff}")
    ck_val = torch.load(path, map_location="cpu", weights_only=False).get("val", {}).get("val_map_std")
    log(f"teacher {path} (val standard mAP {ck_val}), T={k.temperature}, weights {k.weight} / {k.box_weight}")
    return SSDDistiller(
        teacher, k.weight, k.box_weight, k.temperature,
        k.jet_threshold, feature_weight=k.feature_weight
    ).to(device)


def load_float_init(model: JetSSD, cfg: SSDConfig, path: Path, device, log=print) -> None:
    """Copy a float checkpoint into the float model before compression. Its network and input scaling must match."""
    ck = torch.load(path, map_location=device, weights_only=False)
    src = ssd_config_from_dict(ck["config"])
    if src.compress.enabled:
        raise ValueError(f"{path} is a compressed checkpoint; compress.init needs a float one")
    keys = ("widths", "act", "l2norm", "attention", "aux", "n_classes")
    diff = {k: (getattr(src.model, k), getattr(cfg.model, k)) for k in keys if getattr(src.model, k) != getattr(cfg.model, k)}
    if src.data.norm != cfg.data.norm:
        diff["data.norm"] = (src.data.norm, cfg.data.norm)
    if diff:
        raise ValueError(f"compress.init {path} does not match this run's model: {diff}")
    model.load_state_dict(ck["model"])
    log(f"initialised from {path} (epoch {ck.get('epoch')}, val {ck.get('val', {}).get('val_map_std')})")


def build_model(cfg: SSDConfig, device, run_dir: Path | None = None, from_checkpoint: bool = False, log=print):
    """The float JetSSD, or (compress.enabled) its compressed version: initialised from compress.init unless the
    weights come from a checkpoint of this run anyway (`from_checkpoint`)."""
    model = build_ssd(cfg).to(device)
    if not cfg.compress.enabled:
        return model
    from pfjetlite.models.ssd_pq import compress_ssd

    if cfg.compress.init and not from_checkpoint:
        load_float_init(model, cfg, resolve_init(cfg, run_dir), device, log)
        if cfg.run.bn_recal_events > 0:  # the folds copy these statistics
            n = recalibrate_bn(model, bn_recal_loader(cfg, device), device, lambda: autocast(cfg, device))
            log(f"float init: BN statistics recalibrated on {n} training events (DropBlock off)")
    return compress_ssd(model, cfg.compress, cfg.data.norm, epochs=cfg.optim.epochs)


def load_ssd_checkpoint(path: Path, device) -> tuple[JetSSD, SSDConfig]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ssd_config_from_dict(ck["config"])
    model = build_model(cfg, device, from_checkpoint=True)
    model.load_state_dict(ck["model"])
    if cfg.compress.enabled:
        restore_stage_state(model, ck.get("pq_stage"))
    return model, cfg


def stages(cfg: SSDConfig) -> list[tuple[str, int]]:
    """PQuantML's training stages as (name, epochs); a float run has one main stage."""
    c = cfg.compress
    if not c.enabled:
        return [("main", cfg.optim.epochs)]
    return [("pretraining", c.pretraining_epochs), ("main", cfg.optim.epochs), ("fine_tuning", c.fine_tuning_epochs)]


def stage_of(cfg: SSDConfig, epoch: int) -> tuple[str, int, int]:
    """(stage, epoch within it, its length) of a global epoch."""
    start = 0
    for name, n in stages(cfg):
        if epoch < start + n:
            return name, epoch - start, n
        start += n
    raise ValueError(f"epoch {epoch} is past the last stage")


def total_epochs(cfg: SSDConfig) -> int:
    return sum(n for _, n in stages(cfg))


def stage_state(model) -> dict:
    """What PQuantML keeps in Python attributes, not in state_dict: the stage flags and PDP's budget."""
    out = {}
    for name, m in model.named_modules():
        rec = {}
        if hasattr(m, "is_pretraining"):
            rec["is_pretraining"] = bool(m.is_pretraining)
        pl = getattr(m, "pruning_layer", None)
        if pl is not None and hasattr(pl, "init_r"):
            rec["init_r"] = float(pl.init_r)
            rec["pl_pretraining"] = bool(getattr(pl, "_is_pretraining", False))
            rec["pl_finetuning"] = bool(getattr(pl, "_is_finetuning", False))
        if rec:
            out[name] = rec
    return out


def restore_stage_state(model, state: dict | None) -> None:
    if not state:
        return
    mods = dict(model.named_modules())
    for name, rec in state.items():
        m = mods.get(name)
        if m is None:
            continue
        if "is_pretraining" in rec:
            m.is_pretraining = rec["is_pretraining"]
        pl = getattr(m, "pruning_layer", None)
        if pl is not None and "init_r" in rec:
            pl.init_r = rec["init_r"]
            for attr, key in (("_is_pretraining", "pl_pretraining"), ("is_pretraining", "pl_pretraining"),
                              ("_is_finetuning", "pl_finetuning"), ("is_finetuning", "pl_finetuning")):
                if hasattr(pl, attr):
                    setattr(pl, attr, rec[key])


def build_ssd_loaders(cfg: SSDConfig, device, log=print):
    d = cfg.data
    root = d.root if Path(d.root).is_absolute() else str(ROOT / d.root)
    common = dict(norm=d.norm, scale=d.scale, top_w=d.top_w, pt_scale=pt_scale_value(cfg))
    train = make_ssd_dataset(root, d.scheme, "train", d.channels, d.train_limit, cfg.run.seed, augment=d.augment,
                             repeat=d.repeat, **common)
    val = make_ssd_dataset(root, d.scheme, "val", d.channels, d.val_limit, cfg.run.seed, **common)
    if d.warm_cache:
        t0, total, seen = time.time(), 0, set()
        for part in [*train.datasets, *val.datasets]:
            if part.store.dir not in seen:
                seen.add(part.store.dir)
                total += part.store.warm_cache()
        log(f"data cache warm-up: {total / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    kw = dict(num_workers=d.workers, pin_memory=device.type == "cuda", persistent_workers=d.workers > 0)
    g = torch.Generator(device="cpu").manual_seed(cfg.run.seed)
    train_dl = torch.utils.data.DataLoader(train, batch_size=cfg.optim.batch_size, shuffle=True, drop_last=True,
                                           generator=g, **kw)
    val_dl = torch.utils.data.DataLoader(val, batch_size=max(cfg.optim.batch_size, 50), shuffle=False, **kw)
    return train, val, train_dl, val_dl


def bn_recal_loader(cfg: SSDConfig, device):
    """The fixed training events of run.bn_recal_events (no augmentation, one pass, the same order every time; the
    training subset itself if data.train_limit is smaller), for pfjetlite.ssd.bn.recalibrate_bn."""
    d = cfg.data
    root = d.root if Path(d.root).is_absolute() else str(ROOT / d.root)
    n = cfg.run.bn_recal_events if d.train_limit is None else min(cfg.run.bn_recal_events, d.train_limit)
    ds = make_ssd_dataset(root, d.scheme, "train", d.channels, n, cfg.run.seed, norm=d.norm, scale=d.scale,
                          top_w=d.top_w, pt_scale=pt_scale_value(cfg))
    return torch.utils.data.DataLoader(ds, batch_size=max(cfg.optim.batch_size, 50), shuffle=False,
                                       num_workers=d.workers, pin_memory=device.type == "cuda",
                                       generator=torch.Generator().manual_seed(cfg.run.seed))


def autocast(cfg: SSDConfig, device):
    if device.type != "cuda" or cfg.run.amp == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if cfg.run.amp == "bf16" else torch.float16)


@torch.no_grad()
def evaluate_ssd(model, loader, loss_fn: MultiBoxLoss, cfg: SSDConfig, device) -> dict:
    """Loss on grid 1 (the inference grid), detections, and both APs (ssd.ap)."""
    model.eval()
    pri = priors(GRID_LEVELS[:1]).to(device)
    paper, std = PFJetAP(NAMES, cfg.detect.max_distance), StandardAP(NAMES, cfg.detect.max_distance)
    sums, n, n_det = {"loss": 0.0, "loc": 0.0, "cls": 0.0, "reg": 0.0}, 0, 0
    dc = cfg.detect
    for x, jets in loader:
        x, jets = x.to(device, non_blocking=True), jets.to(device, non_blocking=True)
        if cfg.run.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(cfg, device):
            loc, cls, reg = model(x, with_aux=False)
        parts = loss_fn(loc, cls, reg, jets)
        for k in sums:
            sums[k] += float(parts[k]) * len(x)
        n += len(x)
        dets = detect(loc, cls, reg, pri, dc.conf, dc.nms, dc.top_k, dc.score)
        for d, j in zip(dets, jets.cpu().numpy()):
            j = j[j[:, 0] >= 0]
            paper.update(d, j)
            std.update(d, j)
            n_det += len(d)
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["ap"] = paper.compute()
    out["ap_std"] = std.compute()
    out["detections_per_event"] = n_det / max(n, 1)
    return out


def make_optimizer(cfg: SSDConfig, params):
    o = cfg.optim
    if o.optimizer == "sgd":
        return torch.optim.SGD(params, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)
    return torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay)


def _pq_hooks():
    from pquant.core.torch import layers as L

    return L


def fit_ssd(cfg: SSDConfig, run_dir: Path, resume: bool = False, log=print, max_epochs_this_job: int | None = None) -> dict:
    device = torch.device(cfg.run.device if (cfg.run.device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.backends.cudnn.allow_tf32 = cfg.run.tf32
    torch.backends.cuda.matmul.allow_tf32 = cfg.run.tf32
    torch.backends.cudnn.benchmark = True
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    seed_everything(cfg.run.seed)
    compressed = cfg.compress.enabled
    last = run_dir / "checkpoints" / "last.pt"
    resuming = resume and last.exists()

    model = build_model(cfg, device, run_dir, from_checkpoint=resuming, log=log)
    if cfg.run.channels_last:
        model = model.to(memory_format=torch.channels_last)
    levels = GRID_LEVELS if cfg.model.aux else GRID_LEVELS[:1]
    loss_fn = MultiBoxLoss(priors(levels), cfg.model.n_classes, cfg.loss.threshold, cfg.loss.neg_pos,
                           cfg.loss.label_smoothing, weights=cfg.loss.weights, cls=cfg.loss.cls).to(device)
    train_ds, val_ds, train_dl, val_dl = build_ssd_loaders(cfg, device, log)
    distiller = build_distiller(cfg, device, run_dir, log)
    feature_kd = distiller is not None and cfg.distill.feature_weight > 0
    if feature_kd:
        from pfjetlite.ssd.feature_distill import forward_with_features
        log(f"Spatial attention transfer: weight={cfg.distill.feature_weight}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(cfg, params)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, cfg.optim.milestones, cfg.optim.gamma)  # stepped per epoch
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg.run.amp == "fp16")
    n_epochs = total_epochs(cfg)

    start_epoch, best, history = 0, -1.0, []
    if resuming:
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best_map"], ck["history"]
        if compressed:  # the stage flags and PDP's budget are not in state_dict
            restore_stage_state(model, ck.get("pq_stage"))
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        log(f"resumed from {last} at epoch {start_epoch}")
    else:
        if compressed and cfg.compress.calibration_batches > 0:
            from pfjetlite.models.ssd_pq import calibrate

            batches = (x for _, (x, _j) in zip(range(cfg.compress.calibration_batches), train_dl))
            calibrate(model, batches, device, quantile=cfg.compress.calibration_quantile,
                      gate_headroom=cfg.compress.gate_headroom)
            fixed = f", fixed at the {cfg.compress.calibration_quantile:g} quantile" if cfg.compress.dynamic == "never" else ""
            log(f"data lanes calibrated on {cfg.compress.calibration_batches} training batches{fixed}")
        (run_dir / "config.yaml").write_text(__import__("yaml").safe_dump(cfg.to_dict(), sort_keys=False))
        prov = provenance(cfg)
        if compressed:
            from .cost import cost_report

            prov["model"] = {"cost_at_start": cost_report(model)["total"],
                             "init": str(resolve_init(cfg, run_dir)) if cfg.compress.init else None}
        if distiller is not None:
            prov["teacher"] = str(resolve_run_path(cfg.distill.teacher, cfg, run_dir, "distill.teacher"))
        else:
            prov["model"] = {"inference_parameters": inference_parameters(model),
                             "parameters_with_training_branch": sum(p.numel() for p in model.parameters()),
                             "ops_pfjet_counting": count_ops_pfjet(model)}
        (run_dir / "provenance.json").write_text(json.dumps(prov, indent=2))
    log(f"model {inference_parameters(model):,} inference params ({sum(p.numel() for p in params):,} trained) | "
        f"train {len(train_ds)} | val {len(val_ds)} | device {device} | steps/epoch {len(train_dl)}"
        + (f" | compressed, stages {stages(cfg)}" if compressed else ""))

    L = _pq_hooks() if compressed else None
    recal_dl = bn_recal_loader(cfg, device) if not compressed and cfg.run.bn_recal_events > 0 else None
    pruning = compressed and cfg.compress.pruning is not None
    pq_cfg = getattr(model, "pq_config", None)
    metrics_path = run_dir / "metrics.jsonl"
    for epoch in range(start_epoch, n_epochs):
        stage, e_stage, n_stage = stage_of(cfg, epoch)
        if compressed:  # PQuantML's stage hooks, in train_model's order
            if stage == "main" and e_stage == 0:
                L.post_pretrain_functions(model, pq_cfg, train_dl, loss_fn)  # stage flags, PDP budget
            if stage == "fine_tuning" and e_stage == 0:
                L.pre_finetune_functions(model)
            L.pre_epoch_functions(model, e_stage, n_stage)  # PDP ramp; the fold's last-epoch freeze
            if cfg.compress.freeze_bn:  # train on the deployed folds from the first epoch
                for m in model.modules():
                    if hasattr(m, "freeze_statistics") and hasattr(m, "bn_out"):
                        m.freeze_statistics = True
        train_ds.set_epoch(epoch)
        train_dl.generator.manual_seed(cfg.run.seed * 1_000_003 + epoch)
        model.train()
        t0, seen = time.time(), 0
        run = {"loss": 0.0, "loc": 0.0, "cls": 0.0, "reg": 0.0}
        if distiller is not None:
            run.update(kd_cls=0.0, kd_box=0.0)
        if feature_kd:
            run["kd_feature"] = 0.0
        for step, (x, jets) in enumerate(train_dl):
            x, jets = x.to(device, non_blocking=True), jets.to(device, non_blocking=True)
            if cfg.run.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            student_features = None
            with autocast(cfg, device):
                if feature_kd:
                    (loc, cls, reg), student_features = forward_with_features(model, x)
                else:
                    loc, cls, reg = model(x)
            parts = loss_fn(loc, cls, reg, jets)
            loss = parts["loss"]
            if distiller is not None:
                kd = distiller(x, (loc, cls, reg), parts["n_pos"],
                               parts["scored"] if cfg.distill.cells == "scored" else None,
                               student_features=student_features)
                loss = loss + kd["kd"]
                parts.update(loss=loss, kd_cls=kd["kd_cls"], kd_box=kd["kd_box"])
                if feature_kd:
                    parts["kd_feature"] = kd["kd_feature"]
            if pruning:  # PQuantML's per-layer losses (PDP's is 0; kept so a method with one is counted)
                loss = loss + L.get_model_losses(model, torch.zeros((), device=device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.optim.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            seen += len(x)
            for k in run:
                run[k] += float(parts[k].detach()) * len(x)
            if cfg.run.log_every and step % cfg.run.log_every == 0:
                log(f"epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.4f} "
                    f"(loc {float(parts['loc']):.3f} cls {float(parts['cls']):.3f} pT {float(parts['reg']):.3f}) "
                    f"lr {opt.param_groups[0]['lr']:.2e}")
        lr = opt.param_groups[0]["lr"]
        sched.step()
        train_time = time.time() - t0
        rec = {"epoch": epoch, **{f"train_{k}": v / max(seen, 1) for k, v in run.items()}, "lr": lr,
               "train_img_per_s": seen / train_time}
        if compressed:
            rec["stage"] = stage
        if (epoch + 1) % cfg.run.eval_every == 0 or epoch + 1 == n_epochs:
            if recal_dl is not None:  # the statistics of the network as evaluated, stored with it
                rec["bn_recal_events"] = recalibrate_bn(model, recal_dl, device, lambda: autocast(cfg, device))
            val = evaluate_ssd(model, val_dl, loss_fn, cfg, device)
            rec.update({f"val_{k}": val[k] for k in ("loss", "loc", "cls", "reg")}, val_ap=val["ap"],
                       val_ap_std=val["ap_std"], val_map=val["ap"]["map"], val_map_std=val["ap_std"]["map"],
                       val_detections_per_event=val["detections_per_event"])
        if compressed:
            from pfjetlite.models.ssd_pq import lane_bits

            from .cost import cost_report

            L.post_epoch_functions(model, e_stage, n_stage)  # PDP masks; after validation, as in train_model
            rec["cost"] = cost_report(model)["total"]
            rec["lanes"] = lane_bits(model)
        rec["epoch_time_s"] = time.time() - t0
        history.append(rec)
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if "val_map" in rec:
            a = rec["val_ap"]
            cost = f" | BOPs {rec['cost']['bops']:.3e} EBOPs {rec['cost']['ebops']:.3e}" if compressed else ""
            log(f"epoch {epoch}: train {rec['train_loss']:.4f} | val {rec['val_loss']:.4f} | AP (PF-Jet-SSD) "
                f"top {a['ap_top']:.3f} V {a['ap_V']:.3f} H {a['ap_H']:.3f} mAP {a['map']:.3f} | standard mAP "
                f"{rec['val_map_std']:.3f} | {rec['val_detections_per_event']:.1f} det/ev | "
                f"{rec['train_img_per_s']:.0f} img/s{cost}")
        state = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch,
                 "val": {k: v for k, v in rec.items() if k.startswith("val_")}}
        if compressed:
            state["pq_stage"] = stage_state(model)
        if cfg.run.save_every_epoch:
            torch.save(state, run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt")
        key = "val_map" if cfg.run.select == "pfjet" else "val_map_std"
        # a pruned run's best.pt (and so final.pt) is a fine-tuning epoch, whose masks are fixed: an unpruned
        # pretraining epoch or a soft-masked main epoch would score higher and is not the pruned model
        selectable = not pruning or rec.get("stage") == "fine_tuning"
        if selectable and rec.get(key, -1.0) > best:
            best = rec[key]
            torch.save(state, run_dir / "checkpoints" / "best.pt")
        tmp = last.with_suffix(".tmp")
        torch.save({**state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best_map": best, "history": history,
                    "rng": {"torch": torch.get_rng_state()}}, tmp)
        os.replace(tmp, last)
        try:
            from .plots import plot_ssd_run

            plot_ssd_run(run_dir)
        except Exception as e:  # noqa: BLE001  (charts are a convenience; they never stop a run)
            log(f"plots skipped: {e!r}")
        if max_epochs_this_job is not None and epoch + 1 - start_epoch >= max_epochs_this_job:
            break
    complete = bool(history) and history[-1]["epoch"] == n_epochs - 1
    summary = {"complete": complete, "best_val_map": best, "selected_on": cfg.run.select, "epochs": len(history),
               "final": history[-1] if history else None}
    if complete and compressed:
        summary["final_compression"] = finalise(model, cfg, run_dir, val_dl, loss_fn, device, log)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def finalise(model, cfg: SSDConfig, run_dir: Path, val_dl, loss_fn, device, log=print) -> dict:
    """best.pt -> apply_final_compression -> checkpoints/final.pt, evaluated on val again: the stored weights are the
    compressed values, and the val mAP must not change."""
    from pquant.core.torch.layers import apply_final_compression

    from .cost import cost_report

    ck = torch.load(run_dir / "checkpoints" / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    restore_stage_state(model, ck.get("pq_stage"))
    apply_final_compression(model)
    val = evaluate_ssd(model, val_dl, loss_fn, cfg, device)
    before = ck["val"].get("val_map_std")
    out = {"epoch": ck["epoch"], "val_map_std_before": before, "val_map_std_after": val["ap_std"]["map"],
           "cost": cost_report(model)["total"]}
    torch.save({**ck, "model": model.state_dict(), "final_compression": out}, run_dir / "checkpoints" / "final.pt")
    log(f"final compression of best.pt (epoch {ck['epoch']}): standard val mAP {before:.4f} -> "
        f"{val['ap_std']['map']:.4f}; checkpoints/final.pt")
    if cfg.compress.pruning is not None:  # the channel export: the network without its dead channels
        from .channels import remove_dead_channels_of_run

        small, small_cfg, rep = remove_dead_channels_of_run(model, cfg, device)
        val_s = evaluate_ssd(small, val_dl, loss_fn, cfg, device)
        rep["val_map_std"] = val_s["ap_std"]["map"]
        torch.save({**{k: ck[k] for k in ("epoch", "val") if k in ck}, "model": small.state_dict(),
                    "config": small_cfg.to_dict(), "pq_stage": stage_state(small), "channels": rep,
                    "final_compression": out}, run_dir / "checkpoints" / "final-small.pt")
        out["channels"] = {k: rep[k] for k in ("widths", "removed", "val_map_std", "cost")}
        log(f"channel export: widths {rep['widths']}, {rep['cost']['params']} parameters "
            f"(before {rep['cost_before']['params']}), standard val mAP {rep['val_map_std']:.4f}; "
            f"checkpoints/final-small.pt")
    return out
