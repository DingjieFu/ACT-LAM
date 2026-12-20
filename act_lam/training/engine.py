"""Pretrain a registered LAM on visual states with Hydra overrides."""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from accelerate import Accelerator
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from act_lam.data import build_dataloaders
from act_lam.models.representation import build_representation
from act_lam.models.interface import canonical_training_stage
from act_lam.models.lam import build_lam


class _TrainingStepModule(torch.nn.Module):
    """Expose the method-based LAM training contract through DDP forward."""

    def __init__(self, lam: torch.nn.Module) -> None:
        super().__init__()
        self.lam = lam

    def forward(
        self,
        states: torch.Tensor,
        *,
        context: dict[str, Any],
        stage: str,
    ):
        return self.lam.training_step(states, context=context, stage=stage)


def _configure_run_logger(output_dir: Path, rank: int) -> logging.Logger:
    """Create the rank-zero run logger used by Hydra's persistent log file."""

    logger = logging.getLogger("act_lam.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    if rank != 0:
        logger.addHandler(logging.NullHandler())
        return logger

    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    file_handler = logging.FileHandler(
        output_dir / "lam_train.log", mode="a", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def _log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Write one searchable JSON event to the run log and console."""

    payload = {"event": event, **fields}
    logger.log(level, json.dumps(payload, sort_keys=True, default=str))


def run_name(configured_name: str | None, timestamp: datetime | None = None) -> str:
    if configured_name:
        return configured_name
    timestamp = timestamp or datetime.now()
    return f"lam_train-{timestamp:%Y%m%d-%H%M%S}"


def _init_wandb(config: DictConfig, output_dir: Path, rank: int):
    if rank != 0 or not bool(config.wandb.enabled):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("W&B logging is enabled but wandb is not installed") from exc
    return wandb.init(
        project=str(config.wandb.project),
        name=run_name(config.wandb.run_name),
        config=OmegaConf.to_container(config, resolve=True),
        dir=str(output_dir),
    )


# The implementations live in focused modules below. These aliases preserve the
# private names used by the existing training loop during the package migration.
from .checkpoint import (
    gather_runtime_states as _gather_runtime_states,
    load_checkpoint as _load_checkpoint,
    load_model_initialization as _load_model_initialization,
    read_scheduler_metadata as _read_scheduler_metadata,
    _scheduler_metadata,
    save_checkpoint as _save_checkpoint,
)
from .distributed import (
    accumulation_steps,
    configure_determinism,
    lr_multiplier,
)
from .optimizers import build_optimizer
from ..utils.reproducibility import seed_everything as _seed_everything
from .validation import validate
from .visualization import save_validation_visualization as _save_validation_visualization


def run(cfg: DictConfig) -> None:
    training = cfg.training
    stage = canonical_training_stage(str(training.get("stage", "teacher_forcing")))
    selection_metric = str(training.get("selection_metric", "loss"))
    precision = str(training.precision)
    mixed_precision = "no" if precision == "fp32" else precision
    if mixed_precision not in {"no", "bf16", "fp16"}:
        raise ValueError("training.precision must be one of: fp32, bf16, fp16")
    configured_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    accumulation = accumulation_steps(
        int(training.global_batch_size),
        int(cfg.data.batch_size),
        world_size=configured_world_size,
    )
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=accumulation,
        step_scheduler_with_optimizer=False,
    )
    device = accelerator.device
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    local_rank = accelerator.local_process_index
    if world_size != configured_world_size:
        accumulation = accumulation_steps(
            int(training.global_batch_size),
            int(cfg.data.batch_size),
            world_size=world_size,
        )
        accelerator.gradient_state.num_steps = accumulation
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    run_logger = _configure_run_logger(output_dir, rank)
    run_started = time.perf_counter()
    # Keep all stochastic components aligned through the root project seed.
    seed = int(cfg.get("seed", 42))
    _seed_everything(seed + rank)
    torch.set_float32_matmul_precision("high")
    reproducibility = cfg.get("reproducibility", {})
    deterministic = bool(reproducibility.get("deterministic", True))
    deterministic_warn_only = bool(reproducibility.get("warn_only", True))
    configure_determinism(
        enabled=deterministic,
        warn_only=deterministic_warn_only,
    )

    if device.type == "cpu" and rank == 0:
        _log_event(
            run_logger,
            "warning",
            level=logging.WARNING,
            message="CUDA is unavailable; training will run on CPU",
        )

    if rank == 0:
        cuda_name = None
        if device.type == "cuda":
            cuda_name = torch.cuda.get_device_name(device)
        _log_event(
            run_logger,
            "run_started",
            device=str(device),
            cuda_device_name=cuda_name,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            python_version=platform.python_version(),
            host=platform.node(),
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            seed=seed,
            rank_seed=seed + rank,
            deterministic=deterministic,
            deterministic_warn_only=deterministic_warn_only,
            precision=precision,
            stage=stage,
            selection_metric=selection_metric,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    loaders = build_dataloaders(cfg)
    if len(loaders.train) == 0:
        raise RuntimeError("Training loader produced no batches")
    if rank == 0:
        train_dataset = getattr(loaders.train.dataset, "dataset_lengths", None)
        val_dataset = getattr(loaders.val.dataset, "dataset_lengths", None)
        _log_event(
            run_logger,
            "data_ready",
            train_samples=train_dataset,
            validation_samples=val_dataset,
            train_batches_per_epoch=len(loaders.train),
            validation_batches=len(loaders.val),
            sequence_length=int(cfg.data.seq_len),
            image_size=int(cfg.data.image_size),
            micro_batch_size=int(cfg.data.batch_size),
            validation_batch_size=int(cfg.data.val_batch_size),
            num_workers=int(cfg.data.num_workers),
        )
    visualization_cfg = training.get("visualization", {})
    visualization_enabled = bool(visualization_cfg.get("enabled", False))
    visualization_save_local = bool(visualization_cfg.get("save_local", True))
    visualization_log_wandb = bool(visualization_cfg.get("log_wandb", False))
    if visualization_enabled and not (
        visualization_save_local or visualization_log_wandb
    ):
        if rank == 0:
            _log_event(
                run_logger,
                "warning",
                level=logging.WARNING,
                message=(
                    "Validation visualization is enabled but both save_local "
                    "and log_wandb are false; skipping visualization initialization."
                ),
            )
        visualization_enabled = False
    representation = build_representation(
        cfg,
        device,
        rank=rank,
        need_decoder=visualization_enabled,
    )
    model = build_lam(cfg.model, representation, device)
    if stage != "teacher_forcing":
        raise ValueError("ACT-LAM pretraining uses training.stage=teacher_forcing")

    init_from = training.get("init_from")
    if init_from and training.get("resume_from"):
        raise ValueError("training.init_from and training.resume_from are mutually exclusive")
    if init_from:
        init_path = Path(to_absolute_path(str(init_from)))
        _load_model_initialization(
            init_path,
            model,
            device,
            model_config=cfg.model,
            representation_metadata=representation.metadata(),
        )
        if rank == 0:
            _log_event(run_logger, "model_initialized", checkpoint=str(init_path))

    optimizer = build_optimizer(model.parameters(), training.optimizer)
    max_steps = int(training.max_steps)
    periodic_checkpoint_every_steps = int(
        training.get("periodic_checkpoint_every_steps", 0) or 0
    )
    if periodic_checkpoint_every_steps < 0:
        raise ValueError(
            "training.periodic_checkpoint_every_steps must be non-negative"
        )
    current_scheduler_metadata = _scheduler_metadata(training)
    resume_path = None
    effective_scheduler_metadata = current_scheduler_metadata
    if training.get("resume_from"):
        resume_path = Path(to_absolute_path(str(training.resume_from)))
        effective_scheduler_metadata = _read_scheduler_metadata(resume_path)
    scheduler_config = effective_scheduler_metadata.get("config", {})
    if not isinstance(scheduler_config, dict):
        scheduler_config = {}
    scheduler_max_steps = int(effective_scheduler_metadata.get("max_steps", max_steps))
    warmup_steps = int(
        scheduler_config.get("warmup_steps", training.scheduler.get("warmup_steps", 0))
    )
    scheduler_name = str(
        scheduler_config.get("name", training.scheduler.get("name", "constant"))
    ).lower()
    if scheduler_name == "constant":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda _step: 1.0,
        )
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: lr_multiplier(
                step, warmup_steps=warmup_steps, max_steps=scheduler_max_steps
            ),
        )
    else:
        raise ValueError(
            "training.scheduler.name must be one of: constant, cosine"
        )
    step_model = _TrainingStepModule(model)
    step_model, optimizer, scheduler = accelerator.prepare(
        step_model, optimizer, scheduler
    )
    model = accelerator.unwrap_model(step_model).lam

    start_step = 0
    epoch = 0
    batch_in_epoch = 0
    best_val = float("inf")
    if training.get("resume_from"):
        start_step, epoch, batch_in_epoch, best_val = _load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            accelerator.scaler,
            device,
            world_size,
            model_config=cfg.model,
            representation_metadata=representation.metadata(),
            scheduler_metadata=current_scheduler_metadata,
            current_stage=stage,
            rank=rank,
            train_generator=getattr(loaders.train, "generator", None),
            val_generator=getattr(loaders.val, "generator", None),
        )
        if rank == 0:
            _log_event(
                run_logger,
                "training_resumed",
                checkpoint=str(resume_path),
                start_step=start_step,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
                best_validation=best_val,
            )
        if start_step >= max_steps:
            raise ValueError(
                f"Checkpoint step {start_step} is not below max_steps={max_steps}"
            )

    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        _log_event(
            run_logger,
            "model_ready",
            representation=representation.metadata(),
            representation_mode=representation.mode,
            state_channels=representation.state_channels,
            state_shape=representation.state_shape,
            rgb_visualization_available=representation.rgb_visualization_available,
            parameters=sum(p.numel() for p in model.parameters()),
            micro_batch_size=int(cfg.data.batch_size),
            global_batch_size=int(training.global_batch_size),
            accumulation_steps=accumulation,
            max_steps=max_steps,
            periodic_checkpoint_every_steps=periodic_checkpoint_every_steps,
            warmup_steps=warmup_steps,
            learning_rate=float(training.optimizer.learning_rate),
            weight_decay=float(training.optimizer.weight_decay),
            gradient_clip_norm=float(training.gradient_clip_norm),
            start_step=start_step,
            output_dir=str(output_dir),
        )
    accelerator.wait_for_everyone()
    wandb_run = _init_wandb(cfg, output_dir, rank)
    if rank == 0 and visualization_log_wandb and wandb_run is None:
        _log_event(
            run_logger,
            "warning",
            level=logging.WARNING,
            message=(
                "training.visualization.log_wandb=true but W&B is disabled; "
                "images will only be saved locally."
            ),
        )

    if hasattr(loaders.train.batch_sampler, "set_epoch"):
        loaders.train.batch_sampler.set_epoch(epoch)
        loaders.train.batch_sampler.set_start_batch(batch_in_epoch)
    train_iterator = iter(loaders.train)
    for step in range(start_step + 1, max_steps + 1):
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for micro_step in range(accumulation):
            try:
                batch = next(train_iterator)
            except StopIteration:
                epoch += 1
                if hasattr(loaders.train.batch_sampler, "set_epoch"):
                    loaders.train.batch_sampler.set_epoch(epoch)
                    loaders.train.batch_sampler.set_start_batch(0)
                batch_in_epoch = 0
                train_iterator = iter(loaders.train)
                batch = next(train_iterator)
            batch_in_epoch += 1

            observations = batch["observations"].to(device, non_blocking=True)
            with torch.no_grad(), accelerator.autocast():
                states = representation.encode_video(observations)
            with accelerator.accumulate(step_model):
                with accelerator.autocast():
                    context = {
                        key: batch[key]
                        for key in ("actions", "action_mask", "metadata", "dataset_indices")
                        if key in batch
                    }
                    context["global_step"] = step - 1
                    output = step_model(
                        states.detach(), context=context, stage=stage
                    )
                    accelerator.backward(output.loss)
            train_loss += float(output.loss.detach()) / accumulation

        gradient_norm = accelerator.clip_grad_norm_(
            model.parameters(), float(training.gradient_clip_norm)
        )
        optimizer.step()
        scheduler.step()
        step_time_sec = time.perf_counter() - step_started

        if step == 1 or step % int(training.log_every_steps) == 0:
            train_loss = float(
                accelerator.reduce(torch.tensor(train_loss, device=device), reduction="mean")
            )
            gradient_norm_value = float(
                accelerator.reduce(
                    torch.tensor(float(gradient_norm), device=device), reduction="mean"
                )
            )
            if rank == 0:
                log_payload = {
                    "train/loss": train_loss,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "train/epoch": epoch,
                    "train/gradient_norm": gradient_norm_value,
                    "train/step_time_sec": step_time_sec,
                    "train/throughput_samples_per_sec": (
                        float(training.global_batch_size) / max(step_time_sec, 1e-9)
                    ),
                }
                _log_event(
                    run_logger,
                    "train_step",
                    step=step,
                    epoch=epoch,
                    loss=train_loss,
                    learning_rate=optimizer.param_groups[0]["lr"],
                    gradient_norm=gradient_norm_value,
                    step_time_sec=step_time_sec,
                    throughput_samples_per_sec=log_payload[
                        "train/throughput_samples_per_sec"
                    ],
                )
                if wandb_run is not None:
                    wandb_run.log(log_payload, step=step)

        best_checkpoint = False
        if step % int(training.val_every_steps) == 0 or step == max_steps:
            validation_started = time.perf_counter()
            if rank == 0:
                _log_event(run_logger, "validation_started", step=step)
            validation_result = validate(
                model,
                representation,
                loaders.val,
                device,
                precision,
                int(training.val_batches),
                stage=stage,
                collect_visuals=(
                    rank == 0
                    and visualization_enabled
                    and representation.rgb_visualization_available
                ),
                max_visual_samples=int(
                    visualization_cfg.get("max_samples", 4)
                ),
                accelerator=accelerator,
                global_step=step - 1,
            )
            if (
                visualization_enabled
                and representation.rgb_visualization_available
                and rank == 0
            ):
                metrics, visual_payload = validation_result
            else:
                metrics = validation_result
                visual_payload = None
            if rank == 0:
                _log_event(
                    run_logger,
                    "validation_completed",
                    step=step,
                    metrics=metrics,
                    duration_sec=time.perf_counter() - validation_started,
                    rgb_visualization_available=representation.rgb_visualization_available,
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {f"validation/{name}": value for name, value in metrics.items()},
                        step=step,
                    )
                if representation.rgb_visualization_available and visual_payload is not None:
                    max_samples = int(visualization_cfg.get("max_samples", 4))
                    visualization_path = _save_validation_visualization(
                        representation,
                        visual_payload,
                        device=device,
                        accelerator=accelerator,
                        output_dir=output_dir,
                        step=step,
                        max_samples=max_samples,
                        save_local=visualization_save_local,
                        log_wandb=visualization_log_wandb,
                        wandb_run=wandb_run,
                    )
                    if visualization_path is not None:
                        _log_event(
                            run_logger,
                            "validation_visualization_saved",
                            step=step,
                            path=str(visualization_path),
                        )
            if selection_metric not in metrics:
                raise KeyError(
                    f"Selection metric {selection_metric!r} was not produced; "
                    f"available metrics: {sorted(metrics)}"
                )
            if metrics[selection_metric] < best_val:
                best_val = metrics[selection_metric]
                best_checkpoint = True

        latest_checkpoint = (
            step % int(training.checkpoint_every_steps) == 0 or step == max_steps
        )
        periodic_checkpoint_due = (
            periodic_checkpoint_every_steps > 0
            and step % periodic_checkpoint_every_steps == 0
        )
        if best_checkpoint or latest_checkpoint or periodic_checkpoint_due:
            runtime_states = _gather_runtime_states(
                train_generator=getattr(loaders.train, "generator", None),
                val_generator=getattr(loaders.val, "generator", None),
            )
            if rank == 0:
                if best_checkpoint:
                    _save_checkpoint(
                        output_dir / "checkpoint_best.pt",
                        model,
                        optimizer,
                        scheduler,
                        accelerator.scaler,
                        step,
                        epoch,
                        batch_in_epoch,
                        best_val,
                        cfg,
                        representation_metadata=representation.metadata(),
                        world_size=world_size,
                        runtime_states=runtime_states,
                        scheduler_metadata=effective_scheduler_metadata,
                    )
                    _log_event(
                        run_logger,
                        "checkpoint_saved",
                        kind="best",
                        step=step,
                        path=str(output_dir / "checkpoint_best.pt"),
                        best_validation=best_val,
                    )
                if latest_checkpoint:
                    _save_checkpoint(
                        output_dir / "checkpoint_latest.pt",
                        model,
                        optimizer,
                        scheduler,
                        accelerator.scaler,
                        step,
                        epoch,
                        batch_in_epoch,
                        best_val,
                        cfg,
                        representation_metadata=representation.metadata(),
                        world_size=world_size,
                        runtime_states=runtime_states,
                        scheduler_metadata=effective_scheduler_metadata,
                    )
                    _log_event(
                        run_logger,
                        "checkpoint_saved",
                        kind="latest",
                        step=step,
                        path=str(output_dir / "checkpoint_latest.pt"),
                        best_validation=best_val,
                    )
                if periodic_checkpoint_due:
                    periodic_path = output_dir / f"checkpoint_step_{step}.pt"
                    _save_checkpoint(
                        periodic_path,
                        model,
                        optimizer,
                        scheduler,
                        accelerator.scaler,
                        step,
                        epoch,
                        batch_in_epoch,
                        best_val,
                        cfg,
                        representation_metadata=representation.metadata(),
                        world_size=world_size,
                        runtime_states=runtime_states,
                        scheduler_metadata=effective_scheduler_metadata,
                    )
                    _log_event(
                        run_logger,
                        "checkpoint_saved",
                        kind="periodic",
                        step=step,
                        path=str(periodic_path),
                        best_validation=best_val,
                    )
            accelerator.wait_for_everyone()
    if wandb_run is not None:
        wandb_run.finish()
    if rank == 0:
        _log_event(
            run_logger,
            "run_finished",
            final_step=max_steps,
            best_validation=best_val,
            duration_sec=time.perf_counter() - run_started,
        )
