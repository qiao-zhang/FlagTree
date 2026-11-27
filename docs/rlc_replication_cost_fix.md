# RLC replication-sensitive retag fix

Branch: `fix/rlc-replication-cost` (based on `combinations_1`)

This document records the problem, the implementation, and the commands needed to
reproduce the results. The fix is backend-generic: it does not contain any
`combinations` / `pad_circular` special case.

## 1. Problem

`combinations_1` added `88d0b49ed`:

```
[FEATURE][RLC][PPU] Add checks to prevent multiplication of per-thread copies
for replication-sensitive operations
```

The check in `RemoveLayoutConversions.cpp` was:

```cpp
if (afterCopies > beforeCopies)
  reject();
```

It fired on a 1-D `slice` of a div/rem/sqrt chain. This fixed `pad_circular`,
but broke `combinations`:

- `combinations`: RLC-on became 53%-64% slower than RLC-off.
- The reason was not the final layout: the profitable layout needs an
  intermediate `2 -> 16` replication step before reaching the final
  `[1,4]/[16,2]` layout. The local guard rejected the intermediate step.
- `pad_circular` is the opposite case: the target `[1,1]/[1,32]` does not widen
  the per-thread memory vector, and the extra div/rem is a real loss.

A local "copies increased => reject" rule cannot distinguish these two.

## 2. Files changed

| File | Change |
|---|---|
| `lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp` | cost model + downstream vector check |
| `docs/rlc_replication_cost_fix.md` | this note |
| `scripts/rlc_replication_cost_check.sh` | reproducible A/B driver |

## 3. Design

Replace the hard local rejection with two cooperating pieces:

1. **Soft scalar-work cost in the existing cost model.**
   `getReplicationCost(Value, Attribute)` charges
   `8 * perThreadCopies * bytes` for integer div/rem and expensive math.
   The cost is added to both the "before" and "after" side of
   `LayoutPropagation::shouldAcceptProposal()`, and to the rematerialization
   cost in `backwardRematerialization()`.

2. **Terminal memory-vector check for the hard guard.**
   `downstreamWidensMemoryVector(Value)` walks the def-use chain through
   layout-transparent ops, non-widening converts and loads until it finds a
   `convert_layout` whose destination has a wider per-thread memory vector
   (`getContigAlongMemoryOrder(dst) > getContigAlongMemoryOrder(src)`).
   The old hard guard is applied only when this returns false:

```cpp
if (proposalMultipliesPerThreadCopies(proposal) &&
    !downstreamWidensMemoryVector(cvtOp.getResult()))
  return;   // no vectorization benefit -> keep the old conservative behavior
```

```cpp
if (sliceMultipliesPerThreadCopies(slice, layout) &&
    !downstreamWidensMemoryVector(root.get())) {
  return failure();
}
```

Why this is generic:

- `combinations`: the 1-D index chain reaches a 2-D load/store layout change
  from `[1,1]/[4,8]` to `[1,4]/[16,2]`; width `1 -> 4`, so the intermediate
  replication is allowed and the cost model decides.
- `pad_circular`: the chain reaches `[1,1]/[1,32]`; width stays `1`, so the
  guard keeps rejecting the div/rem amplification.
- No op-name / shape / dtype condition is used.

## 4. Code map

File:

```
lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
```

Key functions:

| Function | Purpose |
|---|---|
| `getReplicationCost` | per-thread scalar-work term for div/rem/expensive math |
| `LayoutPropagation::shouldAcceptProposal` | adds replication cost to before/after |
| `LayoutRematerialization::backwardRematerialization` | adds replication delta to remat cost |
| `downstreamWidensMemoryVector` | detects a downstream convert that widens the memory vector |
| `proposalMultipliesPerThreadCopies` | unchanged per-thread copy detector |
| `sliceMultipliesPerThreadCopies` | unchanged remat form of the detector |

Debug output is controlled by `RLC_DEBUG=1`:

```bash
RLC_DEBUG=1 ... 2>&1 | grep '\[rlc\]'
```

The relevant lines are `cost before=... after=...`, `producerSide reject`,
`remat reject`, and `remat slice rejected (per-thread)`.

## 5. Build

This repo already has a configured build directory in the development
environment:

```bash
cd /workspace/FlagTree
cmake --build build/cmake.linux-x86_64-cpython-3.12 \
  --target libtriton.so -j32
```

Create a temporary Python package with the new shared library so the global
site-packages installation is not modified:

```bash
SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
PKG=/tmp/rlc_replication_cost_pkg
rm -rf "$PKG"
mkdir -p "$PKG"
cp -a "$SITE/triton" "$PKG/"
cp /workspace/FlagTree/build/lib.linux-x86_64-cpython-312/triton/_C/libtriton.so \
   "$PKG/triton/_C/libtriton.so"
```

## 6. Reproduction

The helper script runs a repeated-measures A/B (RLC off vs on) on the key ops:

```bash
cd /workspace/FlagTree
scripts/rlc_replication_cost_check.sh
```

Default ops:

```
main:combinations main:pad_circular
```

Override with `OPS`, for example:

```bash
OPS="main:combinations main:pad_circular main:segment_reduce main:any main:all main:im2col main:linalg_matrix_norm main:conv1d" \
  scripts/rlc_replication_cost_check.sh
```

The script writes to `/tmp/rlc_replication_cost_ab` by default and prints the
`ab_compare.py` table.

Manual A/B command for the two key ops:

```bash
cd /workspace/zl_bench
rm -rf /tmp/ab_rlc_fix
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:combinations main:pad_circular \
  --out /tmp/ab_rlc_fix \
  --rounds 6 --min-rounds 6 \
  --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu \
  --a-env FLAGTREE_RLC_ENHANCE=0 \
  --a-name RLC-off \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu \
  --b-env FLAGTREE_RLC_ENHANCE=1 \
  --b-name RLC-on

python ab_compare.py /tmp/ab_rlc_fix
```

Use a fresh Triton cache when changing the compiler binary:

```bash
TRITON_CACHE_DIR=/tmp/triton_cache_rlc_fix_$RANDOM
```

## 7. Results

### Direct benchmark, all dtypes

Commands:

```bash
cd /workspace/FlagGems
PYTHONPATH=/tmp/rlc_replication_cost_pkg \
  FLAGTREE_BACKEND=ppu FLAGTREE_RLC_ENHANCE=1 \
  TRITON_CACHE_DIR=/tmp/triton_cache_comb_fix \
  python -m pytest -q -p no:cacheprovider benchmark/test_combinations.py -s
```

```bash
cd /workspace/FlagGems
PYTHONPATH=/tmp/rlc_replication_cost_pkg \
  FLAGTREE_BACKEND=ppu FLAGTREE_RLC_ENHANCE=1 \
  TRITON_CACHE_DIR=/tmp/triton_cache_padcirc_fix \
  python -m pytest -q -p no:cacheprovider benchmark/test_pad_circular.py -s
```

Observed with the fix (Gems latency, ms):

| op | shape | before fix (branch1) | after fix |
|---|---|---:|---:|
| combinations | `[1024], 2, False` fp16 | ~0.0129 | ~0.0054 |
| combinations | `[128], 4, False` fp16 | ~3.02 | ~1.41 |
| pad_circular | `[256,128,128], [4,4,4,4]` fp16 | ~0.0346 | ~0.0259 |
| pad_circular | `[64,512,512], [2,2,2,2]` fp16 | ~0.0772 | ~0.0772 |

The `pad_circular` reference RLC-off values are `~0.0259` and `~0.0772`, so the
fix restores the original guard's benefit.

### A/B, all dtypes

`ab_compare.py` result for `main:combinations` and `main:pad_circular` with
`--rounds 6 --min-rounds 6` and the upstream dtype sweep:

```
main:combinations@combinations   21 rows   0 faster  0 slower  21 same
main:pad_circular@pad_circular   15 rows   0 faster  0 slower  15 same
```

All 36 rows are `same`; both ops keep the RLC-on layout and neither regresses.

A bfloat16-only spot check gives the same verdict (`7 + 5 = 12 same`).

### Representative ops (bfloat16 spot check)

Command:

```bash
cd /workspace/zl_bench
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:segment_reduce main:any main:all main:im2col \
        main:linalg_matrix_norm main:conv1d \
  --out /tmp/ab_rlc_fix_reps \
  --rounds 6 --min-rounds 6 --dtypes bfloat16 --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1

python ab_compare.py /tmp/ab_rlc_fix_reps
```

Observed summary:

```
main:all@all                17 rows   1 faster  2 slower  14 same  +5.4%  -10.9%
main:any@any                17 rows   1 faster  2 slower  14 same  +5.3%  -10.3%
main:conv1d@conv1d          26 rows   2 faster  4 slower  20 same  +7.7% -15.3%
main:im2col@im2col          16 rows  10 faster  2 slower   4 same +101.6% -6.2%
main:linalg_matrix_norm@... 28 rows   0 faster  0 slower  26 same     -      -
main:segment_reduce@...     25 rows   0 faster  0 slower  25 same     -      -
```

Known follow-ups:

- `all`/`any` `[64, 512, 512]` at ~-10% is **pre-existing** in the
  `combinations_1` guard run (also ~-10.3% / -10.5% there); this fix does not
  introduce it.
- Two `conv1d` float16 shapes (`[16, 24, 2048]`, weight `[96, 12, 7]`) are
  ~-9.3% versus the original `combinations_1` guard. The same run's worst
  `conv1d` regression improved from -38.8% to -15.3%, and `im2col` gained
  +101.6% on its best row, so the net direction is positive but these two rows
  need a follow-up.
- The follow-up should tighten `downstreamWidensMemoryVector` so it does not
  treat a dot-operand / transpose-like layout as a memory vector. The first
  attempt (canonical-order-only) was too strict and broke slice chains; a
  better version should apply the canonical-order check only to full-rank
  blocked layouts and keep slices on their parent-layout path.

Do not use a per-op allowlist; these are the representative cases for the
shared decision point.

## 8. Known limitations and tuning

- `getReplicationCost` is a first-order model: it uses bytes times per-thread
  copies. If a future kernel has a very different div/rem cost profile, tune the
  `8 *` factor rather than adding an op-specific condition.
- `downstreamWidensMemoryVector` follows layout-transparent ops, non-widening
  converts, `tt.load`, and address arithmetic up to depth 12. If a new kernel
  shapes its address chain differently, extend the transparent-op set rather
  than special-casing the kernel.
- The guard is still PPU-scoped (`#ifdef __PPU__`) because the original
  replication-sensitive check is PPU-specific. The cost model and helper are
  backend-neutral and can be lifted if another backend needs the same policy.
- If a future regression appears, first run with `RLC_DEBUG=1` and check the
  `cost before/after` and `producerSide reject` / `remat reject` lines before
  changing the policy.

## 9. Rollback

The change is isolated to one `.cpp` file. To compare with the original guard:

```bash
cd /workspace/FlagTree
git diff 88d0b49ed -- lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
```

The branch can be dropped with:

```bash
git checkout combinations_0
git branch -D fix/rlc-replication-cost
```
