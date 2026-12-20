"""Summarize score histories produced by the official VP2 run_control.py."""

from __future__ import print_function

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def _sha256(path):
    if not path or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(root):
    if not root:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _load_config(path):
    if not path.is_file():
        return {}
    try:
        import yaml

        with path.open("r") as handle:
            value = yaml.safe_load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _nested(config, *keys, default=None):
    value = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--environment", choices=("robosuite", "robodesk"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--goals", type=Path)
    parser.add_argument("--vp2-root", type=Path, default=Path(os.environ.get("ACT_LAM_VP2_ROOT", "external/vp2")))
    parser.add_argument("--robosuite-root", type=Path, default=Path(os.environ.get("ACT_LAM_VP2_ROBOSUITE_ROOT", "external/robosuite-vp2")))
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = _parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    config = _load_config(run_dir / "config.yaml")
    all_rews = run_dir / "all_rews.txt"
    if not all_rews.is_file():
        raise FileNotFoundError("official VP2 run has no all_rews.txt: {}".format(all_rews))
    threshold = 0.05 if args.environment == "robosuite" else 0.0
    trajectories = []
    with all_rews.open("r") as handle:
        for line in handle:
            fields = [item.strip() for item in line.split(",")]
            if not fields or not fields[0]:
                continue
            index = int(fields[0])
            history_path = run_dir / "traj_{}".format(index) / "traj_{}_rews.npy".format(index)
            if not history_path.is_file():
                raise FileNotFoundError("missing official score history: {}".format(history_path))
            history = np.asarray(np.load(history_path), dtype=np.float64).reshape(-1)
            if history.size == 0 or not np.isfinite(history).all():
                raise ValueError("invalid score history: {}".format(history_path))
            minimum = float(history.min())
            final = float(history[-1])
            trajectories.append(
                {
                    "trajectory_id": index,
                    "score_history": history.tolist(),
                    "min_score": minimum,
                    "final_score": final,
                    "success": minimum <= threshold if args.environment == "robosuite" else minimum < threshold,
                }
            )
    successes = sum(int(item["success"]) for item in trajectories)
    goals = args.goals or Path(_nested(config, "env", "goals_dataset", default=""))
    if goals and not goals.is_absolute():
        goals = (run_dir / goals).resolve()
    checkpoint = args.checkpoint
    if checkpoint:
        checkpoint = checkpoint.expanduser().resolve()
    output = args.output or (run_dir / "success_summary.json")
    summary = {
        "format": "act_lam-vp2-official-summary-v1",
        "run_dir": str(run_dir),
        "environment": args.environment,
        "success_rule": "min(score_history) <= 0.05" if args.environment == "robosuite" else "min(score_history) < 0",
        "threshold": threshold,
        "num_trajectories": len(trajectories),
        "num_successes": successes,
        "success_rate": successes / float(len(trajectories)) if trajectories else 0.0,
        "scores": trajectories,
        "configuration": {
            "seed": _nested(config, "seed"),
            "num_trajectories": _nested(config, "num_trajectories"),
            "max_traj_length": _nested(config, "max_traj_length"),
            "n_context": _nested(config, "n_context"),
            "planning_horizon": _nested(config, "planning_horizon"),
            "num_samples": _nested(config, "agent", "optimizer", "num_samples"),
            "replan_interval": _nested(config, "agent", "replan_interval"),
            "gamma": _nested(config, "agent", "optimizer", "gamma"),
            "beta": _nested(config, "agent", "optimizer", "beta"),
            "renderer": _nested(config, "env", "renderer"),
            "precision": _nested(config, "precision"),
        },
        "artifacts": {
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_sha256": _sha256(checkpoint),
            "goals": str(goals) if goals else None,
            "goals_sha256": _sha256(goals),
            "vp2_commit": _git_commit(args.vp2_root),
            "robosuite_commit": _git_commit(args.robosuite_root),
            "code_commit": _git_commit(args.code_root),
            "python": sys.version,
            "python_executable": sys.executable,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({k: summary[k] for k in ("num_trajectories", "num_successes", "success_rate")}, indent=2))


if __name__ == "__main__":
    main()
