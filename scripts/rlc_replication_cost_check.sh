#!/usr/bin/env bash
# Reproduce the RLC replication-sensitive retag A/B check.
#
# Default: compare RLC off/on for combinations and pad_circular.
# Override OPS to cover the representative set, for example:
#
#   OPS="main:combinations main:pad_circular main:segment_reduce main:any \
#        main:all main:im2col main:linalg_matrix_norm main:conv1d" \
#     scripts/rlc_replication_cost_check.sh
#
# The script builds libtriton.so, creates a private Python package under
# /tmp (so the global site-packages is untouched), and runs zl_bench's
# repeated-measures A/B driver.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLAGGEMS_DIR="${FLAGGEMS_DIR:-/workspace/FlagGems}"
ZLBENCH_DIR="${ZLBENCH_DIR:-/workspace/zl_bench}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/cmake.linux-x86_64-cpython-3.12}"
PKG_DIR="${PKG_DIR:-/tmp/rlc_replication_cost_pkg}"
OUT_DIR="${OUT_DIR:-/tmp/rlc_replication_cost_ab}"
ROUNDS="${ROUNDS:-6}"
DTYPES="${DTYPES:-}"          # empty = upstream dtype sweep
OPS="${OPS:-main:combinations main:pad_circular main:mv main:grid_sampler_2d}"
JOBS="${JOBS:-32}"
RECORD="${RECORD:-$ZLBENCH_DIR/runs/ppu/all_1104/base}"

echo "== build libtriton.so"
cmake --build "$BUILD_DIR" --target libtriton.so -j"$JOBS"

LIBTRITON="$(find "$ROOT/build" -type f -path '*/triton/_C/libtriton.so' | head -n 1)"
if [[ -z "$LIBTRITON" ]]; then
  echo "error: libtriton.so not found under $ROOT/build" >&2
  exit 1
fi
echo "   $LIBTRITON"

echo "== prepare private python package: $PKG_DIR"
SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
rm -rf "$PKG_DIR"
mkdir -p "$PKG_DIR"
cp -a "$SITE/triton" "$PKG_DIR/"
cp "$LIBTRITON" "$PKG_DIR/triton/_C/libtriton.so"

echo "== A/B: $OPS"
cd "$ZLBENCH_DIR"
rm -rf "$OUT_DIR"
AB_ARGS=(
  --record "$RECORD"
  --ops $OPS
  --out "$OUT_DIR"
  --rounds "$ROUNDS"
  --min-rounds "$ROUNDS"
  --metrics latency
  --a-pythonpath "$PKG_DIR"
  --a-env FLAGTREE_BACKEND=ppu
  --a-env FLAGTREE_RLC_ENHANCE=0
  --a-name RLC-off
  --b-pythonpath "$PKG_DIR"
  --b-env FLAGTREE_BACKEND=ppu
  --b-env FLAGTREE_RLC_ENHANCE=1
  --b-name RLC-on
)
if [[ -n "$DTYPES" ]]; then
  AB_ARGS+=(--dtypes "$DTYPES")
fi

python ab_run.py "${AB_ARGS[@]}"
python ab_compare.py "$OUT_DIR"

echo "== done: $OUT_DIR"
