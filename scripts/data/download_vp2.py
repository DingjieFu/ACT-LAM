"""CLI for downloading VP2 downstream source files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.downstream.vp2 import DEFAULT_REPO, download_vp2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("ACT_LAM_DATA_ROOT", "datasets")),
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--environment", choices=("robosuite", "robodesk", "all"), default="all"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--include-robodesk-training", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = download_vp2(
        args.data_root,
        repo_id=args.repo_id,
        revision=args.revision,
        environment=args.environment,
        workers=args.workers,
        include_robodesk_training=args.include_robodesk_training,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
