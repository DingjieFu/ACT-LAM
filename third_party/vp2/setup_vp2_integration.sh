#!/usr/bin/env bash
set -euo pipefail

ACT_LAM_ROOT="${ACT_LAM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
ACT_LAM_EXTERNAL_ROOT="${ACT_LAM_EXTERNAL_ROOT:?Set ACT_LAM_EXTERNAL_ROOT to the external dependency root}"
ACT_LAM_VP2_ROOT="${ACT_LAM_VP2_ROOT:-$ACT_LAM_EXTERNAL_ROOT/vp2}"
ALLOW_UNPINNED="${VP2_ALLOW_UNPINNED:-0}"
BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

test -d "$ACT_LAM_VP2_ROOT/.git" || { echo "Missing VP2 checkout: $ACT_LAM_VP2_ROOT" >&2; exit 1; }
actual_commit="$(git -C "$ACT_LAM_VP2_ROOT" rev-parse HEAD)"
expected_commit="$(sed -n 's/^vp2_commit: //p' "$BUNDLE_ROOT/version.yaml")"
if [[ "$ALLOW_UNPINNED" != "1" && "$actual_commit" != "$expected_commit" ]]; then
  echo "VP2 commit mismatch: expected $expected_commit, got $actual_commit" >&2
  echo "Set VP2_ALLOW_UNPINNED=1 only for temporary development." >&2
  exit 1
fi

patch="$BUNDLE_ROOT/patches/0001-vp2-runtime-paths.patch"
if ! git -C "$ACT_LAM_VP2_ROOT" apply --reverse --check "$patch" >/dev/null 2>&1; then
  git -C "$ACT_LAM_VP2_ROOT" apply --check "$patch"
  git -C "$ACT_LAM_VP2_ROOT" apply "$patch"
fi

for relative in \
  vp2/models/act_lam_remote.py \
  vp2/scripts/configs/model/act_lam_remote.yaml; do
  source="$BUNDLE_ROOT/overlay/$relative"
  target="$ACT_LAM_VP2_ROOT/$relative"
  test -f "$source" || { echo "Missing bundle file: $source" >&2; exit 1; }
  mkdir -p "$(dirname "$target")"
  if [[ -e "$target" ]] && ! cmp -s "$source" "$target"; then
    echo "Refusing to overwrite different VP2 file: $target" >&2
    exit 1
  fi
  cp "$source" "$target"
done

echo "ACT-LAM VP2 integration installed at $ACT_LAM_VP2_ROOT"
