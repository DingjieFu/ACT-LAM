#!/usr/bin/env python3
"""Convert a TAP-0729 ``compact`` checkpoint to the ACT-LAM parameter names.

Works for pretraining checkpoints (checkpoint_*.pt), VP2 adapted checkpoints
(adapted_lam_checkpoint_*.pt) and ActionMLP warm-up checkpoints.

    python scripts/tools/convert_legacy_checkpoint.py OLD.pt NEW.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.utils.legacy_checkpoint import convert_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--drop-optimizer", action="store_true", help="Drop optimizer and scheduler states")
    args = parser.parse_args()
    if args.target.exists():
        raise FileExistsError(f"Refusing to overwrite {args.target}")
    payload = torch.load(args.source, map_location="cpu", weights_only=False)
    converted = convert_payload(payload)
    if args.drop_optimizer:
        for key in ("optimizer_state", "scheduler_state", "scaler_state"):
            converted.pop(key, None)
    converted["converted_from"] = str(args.source.resolve())
    args.target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, args.target)
    print(f"wrote {args.target}")


if __name__ == "__main__":
    main()
