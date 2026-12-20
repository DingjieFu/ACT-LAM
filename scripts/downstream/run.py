"""Run a downstream Linear Probe or Visual Planning adaptation task."""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.downstream.datasets import load_lazy_trajectories, load_trajectories
from act_lam.downstream.distributed import (
    broadcast_object,
    make_accelerator,
    resolve_accumulation_steps,
)
from act_lam.downstream.linear_probe import run_linear_probe
from act_lam.downstream.runtime import load_downstream_runtime
from act_lam.downstream.visual_planning import run_visual_planning
from act_lam.utils.experiment_paths import resolve_child_run, write_provenance


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _device(value: str) -> torch.device:
    name = str(value).lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device requests CUDA but CUDA is unavailable")
    return device


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _output_dir(cfg: DictConfig, checkpoint: Path, task: str) -> Path:
    dataset = str(cfg.data.get("name", cfg.data.get("environment", "data")))
    explicit = cfg.output.get("dir")
    if explicit:
        return Path(str(explicit)).expanduser()
    artifact_type = "adaptation" if task == "visual_planning" else "linear_probe"
    configured_name = cfg.output.get("run_name")
    if configured_name:
        run_name = str(configured_name)
    elif task == "visual_planning":
        run_name = f"adaptation_{dataset}_{_timestamp()}"
    else:
        run_name = f"linear_probe_{dataset}_{_timestamp()}"
    return resolve_child_run(
        checkpoint,
        artifact_type,
        dataset=dataset,
        run_name=run_name,
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


@hydra.main(
    config_path="../../configs",
    config_name="downstream/linear_probe",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    task = str(cfg.task).lower()
    if task not in {"linear_probe", "visual_planning"}:
        raise ValueError("task must be linear_probe or visual_planning")
    seed = int(cfg.get("seed", 42))
    precision = str(cfg.runtime.get("precision", "fp32"))
    accelerator = None
    adaptation = cfg.adaptation if task == "visual_planning" else None
    if task == "visual_planning":
        local_batch_size = int(adaptation.get("batch_size", 10))
        global_value = adaptation.get("global_batch_size")
        global_batch_size = None if global_value is None else int(global_value)
        accumulation_value = adaptation.get("gradient_accumulation_steps")
        configured_accumulation = (
            None if accumulation_value is None else int(accumulation_value)
        )
        configured_world_size = int(os.environ.get("WORLD_SIZE", "1"))
        accumulation = resolve_accumulation_steps(
            global_batch_size,
            local_batch_size,
            configured_world_size,
            configured_accumulation,
        )
        accelerator = make_accelerator(
            precision,
            str(cfg.runtime.get("device", "auto")),
            gradient_accumulation_steps=accumulation,
        )
        actual_accumulation = resolve_accumulation_steps(
            global_batch_size,
            local_batch_size,
            accelerator.num_processes,
            configured_accumulation,
        )
        if actual_accumulation != accumulation:
            accelerator.gradient_state.num_steps = actual_accumulation
        device = accelerator.device
    else:
        device = _device(cfg.runtime.get("device", "auto"))
    _seed(seed)
    if task == "visual_planning":
        init_from = adaptation.get("init_from")
        resume_from = adaptation.get("resume_from")
        if init_from and resume_from:
            raise ValueError("adaptation.init_from and adaptation.resume_from are mutually exclusive")
        checkpoint_value = resume_from or init_from or cfg.model.get("checkpoint")
        if not checkpoint_value:
            raise ValueError("visual planning requires adaptation.init_from or adaptation.resume_from")
        required_methods = ("get_latent_actions", "rollout_from_context")
        freeze_model = False
    else:
        checkpoint_value = cfg.model.get("checkpoint")
        if not checkpoint_value:
            raise ValueError("model.checkpoint is required")
        required_methods = ("get_latent_actions",)
        freeze_model = True
    runtime = load_downstream_runtime(
        checkpoint_value,
        device=device,
        precision=precision,
        required_methods=required_methods,
        freeze_model=freeze_model,
    )
    output = _output_dir(cfg, runtime.checkpoint, task)
    if accelerator is not None:
        output = Path(
            broadcast_object(
                accelerator, str(output) if accelerator.is_main_process else None
            )
        )
    if accelerator is None or accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "config.json", OmegaConf.to_container(cfg, resolve=True))
        _write_json(output / "runtime.json", runtime.metadata)
        if task == "visual_planning":
            adapter_init = cfg.adapter.get("init_from")
            parent_artifacts = {}
            if adapter_init:
                parent_artifacts["action_adapter"] = str(Path(str(adapter_init)).expanduser())
            write_provenance(
                output,
                runtime.checkpoint,
                "adaptation",
                parent_artifacts=parent_artifacts,
            )
        else:
            write_provenance(output, runtime.checkpoint, "linear_probe")

    if task == "linear_probe":
        train_split = str(cfg.data.get("split", "train"))
        eval_split = str(cfg.probe.get("eval_split", "test"))
        load_mode = str(cfg.data.get("load_mode", "lazy")).lower()
        if load_mode == "lazy":
            loader = load_lazy_trajectories
        elif load_mode == "eager":
            loader = load_trajectories
        else:
            raise ValueError("data.load_mode must be lazy or eager")
        train = loader(cfg.data, split=train_split)
        evaluation = loader(cfg.data, split=eval_split)
        metrics = run_linear_probe(
            runtime,
            train,
            evaluation,
            {
                **dict(cfg.probe),
                "seq_len": cfg.data.seq_len,
                "stride": cfg.data.stride,
                "data_root": str(cfg.data.root),
                "load_mode": load_mode,
                "seed": seed,
                "cache_dir": (
                    str(cfg.cache.root) if bool(cfg.cache.enabled) else None
                ),
            },
            output_dir=output,
        )
    else:
        train_split = str(cfg.data.get("train_split", "train"))
        eval_split = str(cfg.data.get("eval_split", "validation"))
        load_mode = str(cfg.data.get("load_mode", "lazy")).lower()
        if load_mode == "lazy":
            loader = load_lazy_trajectories
        elif load_mode == "eager":
            loader = load_trajectories
        else:
            raise ValueError("data.load_mode must be lazy or eager")
        train = loader(cfg.data, split=train_split)
        evaluation = loader(cfg.data, split=eval_split)
        metrics = run_visual_planning(
            runtime,
            train,
            evaluation,
            {
                "adapter": dict(cfg.adapter),
                "adaptation": dict(cfg.adaptation),
                "data": dict(cfg.data),
                "seed": seed,
            },
            output_dir=output,
            accelerator=accelerator,
        )
    if accelerator is None or accelerator.is_main_process:
        _write_json(
            output / "summary.json",
            {
                "task": task,
                "output_dir": str(output),
                "source_lam": runtime.metadata.get("source_lam"),
                **metrics,
            },
        )
        print(f"downstream_output={output}")


if __name__ == "__main__":
    main()
