"""CLI for staged dataset extraction and manifest finalization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.data.preparation import (  # noqa: E402
    download_dataset,
    extract_dataset,
    finalize_dataset,
)
from act_lam.utils.paths import data_root  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, extract, and finalize one ACT-LAM dataset"
    )
    parser.add_argument("dataset", help="Registered dataset name")
    parser.add_argument(
        "--stage",
        choices=("download", "extract", "finalize", "all"),
        default="all",
    )
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--camera-key", default="image")
    parser.add_argument("--frames-root", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--manifest-splits", nargs="+", default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-ratio", type=float, default=0.8)
    parser.add_argument("--sample-downsample-rate", type=int, default=1)
    parser.add_argument("--train-sample-downsample-rate", type=int, default=1)
    parser.add_argument("--val-sample-downsample-rate", type=int, default=10)
    parser.add_argument("--test-sample-downsample-rate", type=int, default=1)
    parser.add_argument("--include-pose", action="store_true")
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--source-url", default=None)
    return parser


def main() -> None:
    args = _parser().parse_args()
    manifest_splits = args.manifest_splits
    if manifest_splits is None:
        manifest_splits = (
            ["train", "validation", "test"]
            if args.dataset == "ssv2"
            else ["train", "validation"]
        )
    kwargs = {
        "accept_license": args.accept_license,
        "workers": args.workers,
        "max_episodes": args.max_episodes,
        "camera_key": args.camera_key,
        "frames_root": args.frames_root,
        "splits": tuple(args.splits),
        "manifest_splits": tuple(manifest_splits),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "seq_len": args.seq_len,
        "frame_skip": args.frame_skip,
        "val_ratio": args.val_ratio,
        "split_ratio": args.split_ratio,
        "sample_downsample_rate": args.sample_downsample_rate,
        "train_sample_downsample_rate": args.train_sample_downsample_rate,
        "val_sample_downsample_rate": args.val_sample_downsample_rate,
        "test_sample_downsample_rate": args.test_sample_downsample_rate,
        "include_pose": args.include_pose,
        "split_dir": args.split_dir,
        "source_dir": args.source_dir,
        "source_url": args.source_url,
        "seed": args.seed,
        "overwrite": args.overwrite,
    }
    results: list[dict[str, object]] = []
    if args.stage in {"download", "all"}:
        results.append(download_dataset(args.dataset, args.data_root, **kwargs))
    if args.stage in {"extract", "all"}:
        results.append(extract_dataset(args.dataset, args.data_root, **kwargs))
    if args.stage in {"finalize", "all"}:
        results.append(finalize_dataset(args.dataset, args.data_root, **kwargs))
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
