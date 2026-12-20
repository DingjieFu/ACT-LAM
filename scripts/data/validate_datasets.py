"""Validate all files referenced by one finalized ACT-LAM dataset manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.data.preparation import dataset_root  # noqa: E402
from act_lam.data.validation import validate_prepared_dataset  # noqa: E402
from act_lam.utils.paths import data_root  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate every finalized sequence, RGB frame, and action array"
    )
    parser.add_argument("dataset", help="Prepared dataset name")
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--split", action="append", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Decode RGB and validate actions and optional RECON pose arrays",
    )
    parser.add_argument("--check-rgb", action="store_true")
    parser.add_argument("--check-actions", action="store_true")
    parser.add_argument("--check-pose", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.full:
        check_rgb = check_actions = True
        check_pose = None
    else:
        check_rgb = bool(args.check_rgb)
        check_actions = bool(args.check_actions)
        check_pose = bool(args.check_pose)
    splits = args.split or [None]
    results = []
    for split in splits:
        results.append(
            validate_prepared_dataset(
                dataset_root(args.data_root, args.dataset),
                split=split,
                workers=args.workers,
                check_rgb=check_rgb,
                check_actions=check_actions,
                check_pose=check_pose,
            )
        )
    print(json.dumps({"dataset": args.dataset, "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
