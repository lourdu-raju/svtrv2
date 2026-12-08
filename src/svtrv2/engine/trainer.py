"""Training orchestration: one epoch at a time, resume-safe, finetune-aware."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.amp import autocast

from ..config import NUM_CLASSES, validate_bins
from ..data import build_loaders, save_splits
from ..decoding.codec import CTCCodec
from ..losses import SGMLoss, UniformAlignmentLoss
from ..models.network import SVTRNet
from ..models.variants import count_parameters, get_variant, resolve_model_name
from ..utils.artifacts import write_json
from .checkpoints import (
    load_training_init,
    restore_msr_bins_into,
    save_checkpoint,
)
from .evaluator import evaluate
from .memory import preflight_memory
from .objective import loss_weights
from .optimization import ModelEMA, build_optimizer, build_scheduler
from .progress import format_duration, progress
from .run import RunDirectory
from .runtime import (
    amp_dtype,
    describe_device,
    resolve_device,
    restore_rng_state,
    seed_all,
    thread_defaults,
)

log = logging.getLogger(__name__)


def _train_epoch(
    net: SVTRNet,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: dict[str, Any],
    epoch: int,
    ema: ModelEMA | None,
    ctc_loss: nn.Module,
    align_loss: nn.Module,
    sgm_loss: nn.Module,
    scaler: torch.amp.GradScaler,
    fwd_features,
    fwd_sgm,
) -> dict[str, float]:
    net.train()
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    dtype = amp_dtype(cfg, device)
    ctc_w, align_w, sgm_w = loss_weights(epoch, cfg)
    memfmt = (
        torch.channels_last
        if cfg.get("channels_last", False) and device.type == "cuda"
        else torch.contiguous_format
    )

    sums = dict(total=0.0, ctc=0.0, align=0.0, sgm=0.0)
    steps = 0
    for images, targets, lengths, _labels, padded, _bin, content in progress(
        loader, desc=f"epoch {epoch}"
    ):
        images = images.to(device, non_blocking=True).to(memory_format=memfmt)
        targets = targets.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        padded = padded.to(device, non_blocking=True)

        with autocast(device.type, dtype=dtype, enabled=use_amp):
            feats = fwd_features(images)
            log_probs = net.head(feats.float()).float().log_softmax(2)

            b, t, _ = log_probs.shape
            in_len = torch.full((b,), t, dtype=torch.long, device=device)
            loss_ctc = ctc_loss(
                log_probs.permute(1, 0, 2), targets, in_len, lengths
            )
            loss = ctc_w * loss_ctc

            loss_align = torch.zeros((), device=device)
            if align_w > 0:
                span = content if cfg.get("align_content_only", False) else None
                loss_align = align_loss(log_probs, padded, lengths, in_len, span)
                loss = loss + align_w * loss_align

            loss_sgm = torch.zeros((), device=device)
            if sgm_w > 0:
                loss_sgm = sgm_loss(fwd_sgm(feats.float(), padded), padded)
                loss = loss + sgm_w * loss_sgm

        optimizer.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 5.0))
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= before
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 5.0))
            optimizer.step()
            stepped = True
        if ema is not None and stepped:
            ema.update(net)

        sums["total"] += float(loss.detach())
        sums["ctc"] += float(loss_ctc.detach())
        sums["align"] += float(loss_align.detach())
        sums["sgm"] += float(loss_sgm.detach())
        steps += 1

    return {k: v / max(steps, 1) for k, v in sums.items()}


def fit(
    variant: str,
    data_dir: str,
    cfg: dict[str, Any],
    project: str = "runs",
    name: str = "exp",
) -> str:
    """Train or continue a run and return the path of the best checkpoint."""
    thread_defaults()
    device = resolve_device(cfg.get("device"))
    seed_all(cfg.get("seed", 42))
    codec = CTCCodec()

    variant = resolve_model_name(variant)
    v = get_variant(variant)
    run = RunDirectory.ensure(project, name)
    split_dir = run.splits

    # A fine-tune must continue on the canvas its base model was trained
    # for.  Load bins from the --init-ckpt before building the loaders.
    init_ckpt_path = cfg.get("init_ckpt")
    if init_ckpt_path and not cfg.get("keep_active_bins"):
        from ..utils.security import read_checkpoint

        ck = read_checkpoint(
            init_ckpt_path,
            map_location="cpu",
            trusted_legacy=bool(cfg.get("trusted_legacy", False)),
        )
        if restore_msr_bins_into(cfg, ck):
            b0 = cfg["msr_bins"][0]
            log.info(
                "geometry: adopted from --init-ckpt (%s)",
                " / ".join(
                    f"{b['name']}<{b['max_ar']}:{b['height']}x{b['width']}"
                    for b in cfg["msr_bins"]
                ),
            )
            cfg["img_h"] = int(b0["height"])
        del ck

    cfg["msr_bins"] = list(validate_bins(cfg["msr_bins"]))

    train_loader, val_loader, test_loader, meta = build_loaders(
        data_dir, cfg, codec, str(split_dir) if split_dir.is_dir() else None
    )
    save_splits(meta["splits"], split_dir)

    model_cfg: dict[str, Any] = dict(
        num_classes=NUM_CLASSES,
        dims=v.dims,
        depths=v.depths,
        drop=v.drop,
        drop_path=v.drop_path,
        blank_bias=float(cfg.get("blank_bias", -2.0)),
        pad_mode=cfg.get("pad_mode", "edge"),
        msr=True,
        msr_bins=[dict(b) for b in cfg["msr_bins"]],
    )
    net = SVTRNet(**{k: v_ for k, v_ in model_cfg.items() if k != "msr_bins" and k != "pad_mode" and k != "msr"}).to(device)
    use_cl = bool(cfg.get("channels_last", False)) and device.type == "cuda"
    if use_cl:
        net = net.to(memory_format=torch.channels_last)

    init_ckpt = cfg.get("init_ckpt")
    if init_ckpt:
        init_path = Path(init_ckpt)
        if not init_path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {init_path}")
        ck = load_training_init(
            net,
            str(init_path),
            prefer_ema=True,
            trusted_legacy=bool(cfg.get("trusted_legacy", False)),
        )
        if ck.get("model_name") and resolve_model_name(ck["model_name"]) != variant:
            log.warning(
                "init checkpoint model %s does not match requested variant %s; "
                "continuing with loaded weights",
                ck["model_name"],
                variant,
            )
        log.info("initialized from %s", init_path)
        if not cfg.get("finetune"):
            log.warning(
                "--init-ckpt without finetune=True restarts the alignment "
                "warmup and SGM ramp from epoch 1 (measured: 83.9%% -> 69.5%% "
                "on a held-out benchmark). Set finetune=True unless you mean it."
            )

    # Memory preflight at the training batch size, before the long run.
    try:
        report = preflight_memory(net, cfg, device)
        write_json(run.preflight, report)
    except MemoryError:
        raise
    except Exception as exc:  # pragma: no cover
        log.warning("preflight skipped (%s)", exc)

    optimizer = build_optimizer(net, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    align_loss = UniformAlignmentLoss()
    sgm_loss = SGMLoss()
    ema = ModelEMA(net, cfg.get("ema_decay", 0.9999))
    eval_ema = bool(cfg.get("eval_ema", True))

    use_amp = cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype(cfg, device) == torch.float16
    )

    best, wait, history = -1.0, 0, []
    start_epoch = 1

    if cfg.get("resume"):
        if not run.last.exists():
            raise FileNotFoundError(
                f"--resume was given but {run.last} does not exist"
            )
        from ..utils.security import read_checkpoint

        ck = read_checkpoint(
            run.last,
            map_location=device,
            trusted_legacy=bool(cfg.get("trusted_legacy", False)),
        )
        net.load_state_dict(ck["model_state"])
        ema.load_state_dict(
            {k: ck[k] for k in ("ema_state", "ema_decay", "ema_updates") if k in ck}
            or {"ema_state": ck["ema_state"]}
        )
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        if "scaler_state" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state"])
        restore_rng_state(ck.get("rng_state"))
        start_epoch = int(ck["epoch"]) + 1
        best = float(ck.get("best", -1.0))
        wait = 0 if cfg.get("resume_reset_patience") else int(ck.get("wait", 0))
        history = list(ck.get("history", []))
        log.info(
            "resumed from epoch %d (best %.4f, patience %d)",
            start_epoch,
            best,
            wait,
        )

    fwd_features, fwd_sgm = net.forward_features, net.forward_sgm
    if cfg.get("compile", True) and device.type == "cuda":
        try:
            # Keep the "Not enough SMs" notice down to ERROR -- it fires on
            # low-SM parts, has no setting, and clutters the log.
            logging.getLogger("torch._inductor.utils").setLevel(logging.ERROR)
            mode = cfg.get("compile_mode")
            fwd_features = torch.compile(net.forward_features, dynamic=False, mode=mode)
            fwd_sgm = torch.compile(net.forward_sgm, dynamic=False, mode=mode)
            log.info(
                "compile on (mode=%s; first batch per MSR bin pays the compile cost)",
                mode or "default",
            )
        except Exception as exc:
            fwd_features, fwd_sgm = net.forward_features, net.forward_sgm
            log.warning("compile unavailable (%s) - running eager", type(exc).__name__)

    pc = count_parameters(net)
    info = describe_device(device)
    log.info(
        "variant=%s train=%d inference=%d device=%s",
        variant,
        pc["train"],
        pc["inference"],
        info["name"],
    )
    log.info("data=%s split=%s", data_dir, meta["counts"])

    start_time = time.perf_counter()
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        sampler = getattr(train_loader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        tr = _train_epoch(
            net,
            train_loader,
            optimizer,
            device,
            cfg,
            epoch,
            ema,
            ctc_loss,
            align_loss,
            sgm_loss,
            scaler,
            fwd_features,
            fwd_sgm,
        )
        scheduler.step()

        eval_net = ema.ema if eval_ema else net
        val = evaluate(eval_net, val_loader, device, cfg, codec, ctc_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append(
            dict(
                epoch=epoch,
                lr=lr,
                **{f"train_{k}": v for k, v in tr.items()},
                **{k: val[k] for k in ("loss", "exact", "char_acc", "cer")},
            )
        )

        # Rank on exact-match, tie-broken by character accuracy, so
        # best.pth still tracks a genuinely improving model before the
        # first exact match appears.
        score = val["exact"] + 0.01 * val["char_acc"]
        improved = score > best or not run.best.exists()
        if improved:
            save_checkpoint(
                run.best,
                eval_net,
                ema,
                variant,
                model_cfg,
                cfg,
                epoch,
                val,
                best_uses_ema=eval_ema,
            )
        if score > best:
            best, wait, mark = score, 0, " *"
        else:
            wait += 1
            mark = ""
        save_checkpoint(
            run.last,
            net,
            ema,
            variant,
            model_cfg,
            cfg,
            epoch,
            val,
            best_uses_ema=eval_ema,
            include_trainer_state=True,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best=best,
            wait=wait,
            history=history,
        )

        log.info(
            "ep %d/%d loss=%.4f ctc=%.4f align=%.4f sgm=%.4f val=%.4f "
            "exact=%.1f%% char=%.1f%% cer=%.4f lr=%.2e p=%d%s",
            epoch,
            cfg["epochs"],
            tr["total"],
            tr["ctc"],
            tr["align"],
            tr["sgm"],
            val["loss"],
            val["exact"] * 100,
            val["char_acc"] * 100,
            val["cer"],
            lr,
            wait,
            mark,
        )
        write_json(run.history, history)
        if wait >= cfg.get("patience", 60):
            log.info("early stop at epoch %d", epoch)
            break

    if test_loader is not None and run.best.exists():
        from ..utils.security import read_checkpoint

        ckpt = read_checkpoint(run.best, map_location=device)
        net.load_state_dict(ckpt["model_state"])
        test = evaluate(net, test_loader, device, cfg, codec, ctc_loss)
        log.info(
            "test exact=%.1f%% char=%.1f%% cer=%.4f n=%d",
            test["exact"] * 100,
            test["char_acc"] * 100,
            test["cer"],
            int(test["n"]),
        )
        write_json(run.test_report, test)

    log.info("elapsed %s", format_duration(time.perf_counter() - start_time))
    return str(run.best)


class Trainer:
    """Object wrapper over ``fit``, for the documented package API."""

    def __init__(
        self,
        variant: str,
        data_dir: str,
        cfg: dict[str, Any],
        project: str = "runs",
        name: str = "exp",
    ) -> None:
        self.variant = variant
        self.data_dir = data_dir
        self.cfg = dict(cfg)
        self.project = project
        self.name = name
        self.best_path: str | None = None

    def fit(
        self,
        epochs: int | None = None,
        resume_from: str | None = None,
    ) -> str:
        cfg = dict(self.cfg)
        if epochs is not None:
            cfg["epochs"] = epochs
        if resume_from:
            cfg["init_ckpt"] = resume_from
        self.best_path = fit(self.variant, self.data_dir, cfg, self.project, self.name)
        return self.best_path
