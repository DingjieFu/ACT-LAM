"""CLI for downloading one registered ACT-LAM dataset source."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.data.preparation import download_dataset  # noqa: E402
from act_lam.utils.paths import data_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Registered dataset name")
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--source-url", default=None)
    args = parser.parse_args()
    result = download_dataset(
        args.dataset,
        args.data_root,
        source_dir=args.source_dir,
        source_url=args.source_url,
        workers=args.workers,
        accept_license=args.accept_license,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
