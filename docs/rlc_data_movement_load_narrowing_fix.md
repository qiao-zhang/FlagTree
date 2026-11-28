# RLC pure-data-movement load narrowing fix

This note records the `grid_sampler_2d` / `nonzero_numpy` investigation. It is
the third RLC change on top of `453f0e5ba` and `bf806185e`.

## 1. Context

From `runs/ppu/1127_1027_recheck`, `gate=changed`:

| op | shape | gap |
|---|---|---:|
| `grid_sampler_2d` | fp32 `[2,64,32,32]` | **-54.8%** |
| `grid_sampler_2d` | fp32 `[4,256,16,16]` | **-55.2%** |
| `grid_sampler_2d` | fp32 `[8,3,64,64]` | **-53.0%** |
| `grid_sampler_2d` | fp32 `[1,3,112,112]` | **-40.5%** |
| `nonzero_numpy` | `[64,64]` i16/bool/bf16/fp32 | -10% ~ -17% |

Both are pure data-movement / gather kernels. `functionHasComputeAnchors()`
returns false for them, so `memoryMovementOnly` is true in the small-component
solver.

## 2. Root cause: the load is narrowed

For `grid_sampler_2d` fp32 `[2,64,32,32]`, the A/B TTGIR is:

**RLC off**

```mlir
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
...
%gx = tt.load %gx_ptr, %mask : tensor<1024x!tt.ptr<f32>, #blocked>
%v00 = tt.load ... : tensor<1024x!tt.ptr<f32>, #blocked>
tt.store %out, %result : tensor<1024x!tt.ptr<f32>, #blocked>
```

No converts.

**RLC on before fix**

```mlir
#blocked  = [4]
#blocked1 = [1]
...
%gx = tt.load ... : tensor<1024x!tt.ptr<f32>, #blocked1>   // 4 -> 1
%x0 = convert_layout ... #blocked1 -> #blocked
%wx1 = convert_layout ... #blocked1 -> #blocked
```

RLC retaggs the `gx` load from `sizePerThread=4` to `1` to remove a convert, but
the narrower load is 4x less vectorized. The existing real-contiguity check
only rejects *widening* past the real contiguity:

```text
[rlc] real-contiguity skip(no-widen) ptr=... cur=4 tgt=1
```

so a narrowing retag passes.

## 3. Fix

A small rule in `commitIfProfitable`, scoped to `memoryMovementOnly`:

```cpp
if (memoryMovementOnly) {
  for (auto &it : proposal) {
    if (!isa<LoadOp>(it.first.getDefiningOp()))
      continue;
    auto currentType = ...;
    auto targetType = currentType.cloneWithEncoding(it.second);
    if (getContigAlongMemoryOrder(targetType) <
        getContigAlongMemoryOrder(currentType))
      return false;   // [rlc] reject narrowing load retag
  }
}
```

It does not affect compute kernels: they may legitimately trade vector width for
compute layout. It only refuses a pure gather/copy load retag that loses
per-thread memory vector width.

## 4. Approaches tried and rolled back

1. **Count net new converts over the proposal and reject positive.**
   `grid_sampler`'s large proposal reported `removed=16`, but a simulated net
   count of `-36`; the final IR still had `+2` converts. The added boundaries
   were on values outside the proposal's direct use/def edges, so the counter
   was not reliable and the rule did not fix the kernel.
2. **Reject a load retag whose direct consumers take another layout.**
   The `gx` load is not a direct proposal value in the set that produces
   `x0`/`wx1`; the check never fired.
3. **Reject narrowing stores.**
   `nonzero_numpy` retags its index store from `sizePerThread=8/4` to `1` and
   pays a convert, but that store layout is chosen by global propagation, not
   by a small-component proposal; the proposal-side guard did not see it.

The final change keeps only the load-narrowing guard, which is a clear,
single-condition filter.

## 5. Results

### grid_sampler_2d

6-round, all dtypes A/B:

```
main:grid_sampler_2d@grid_sampler_2d   12 rows   0 faster  0 slower  12 same
```

Before the fix the four fp32 shapes were **-40.5% ~ -55.2%**. They are now
`same`, and the TTGIR matches RLC off (no narrowing `gx` load, no `x0`/`wx1`
converts).

### nonzero_numpy

6-round, all dtypes A/B:

```
main:nonzero_numpy@nonzero_numpy   48 rows
faster 7, slower 5, same 29, undecided 7, worst -14.2%
```

Latest full run (`1127_1811_recheck_166dd128`) sees 27 changed rows:

```
faster 9, slower 6, same 11, undecided 1, worst -18.3%
```

This is **partial**: the load-narrowing rule does not cover nonzero's
store-side narrowing. The remaining slow rows are on `[64,64]` and come from
the index store layout, not the input load. Two additional store-side attempts
were tried and reverted:

- a narrowing-store proposal guard: the store layout is chosen by global
  propagation, so the proposal never saw it;
- forcing `storeEncoding = {}` for memory-movement stores at rewrite time: it
  kept the baseline store layout but left the value-side convert, and nonzero
  stayed at 6 slower / worst -19.0%.

A proper follow-up needs a post-propagation store anchor or a store access
quality pass, not another proposal-side condition. `nonzero_numpy` is not
required for the grid fix; leaving it as follow-up keeps this change small.

### Latest full run

`1127_1811_recheck_166dd128` (FlagTree `166dd128`, all dtypes, 6-10 rounds):

```
main:grid_sampler_2d   12 rows  12 same
main:combinations       9 rows   9 same
main:pad_circular       6 rows   6 same
main:mv                8 rows   8 same
main:nonzero_numpy    27 rows   9 faster / 6 slower / 11 same / 1 undecided
```

Overall: `455 faster / 253 slower / 1638 same / 51 undecided`; this is slightly
better than the previous `1127_1027` (`458 / 256 / 1621 / 62`) and the
`grid_sampler` fp32 rows are gone from the slower list. The one `FAIL` is
`slow_conv2d_backward` on the B side (`dtype_fallback`), unrelated to this
change.

### Regression check

A/B of `combinations`, `pad_circular`, `mv` after the load-narrowing rule:

```
main:combinations@combinations   21 rows  21 same
main:pad_circular@pad_circular   15 rows  15 same
main:mv@mv                       15 rows  14 same, 1 undecided
```

No regression. The rule only triggers for a load in a pure data-movement
kernel whose target per-thread memory vector is narrower.

## 6. Impact and rollback

- **Scope**: one condition in `commitIfProfitable`, only for
  `memoryMovementOnly` and only for `LoadOp` values.
- **Expected reuse**: pure gather/copy kernels where RLC narrows a load to
  remove a bridge (`grid_sampler`, similar vision/index kernels).
- **Not covered**: store-side narrowing (`nonzero_numpy` remaining rows) and
  global-propagation store layouts.
- **Rollback**: revert the commit; the original `real-contiguity skip(no-widen)`
  behavior returns.

## 7. Reproduction

```bash
cd /workspace/zl_bench
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:grid_sampler_2d main:nonzero_numpy \
  --out /tmp/ab_dm_fix \
  --rounds 6 --min-rounds 6 --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1

python ab_compare.py /tmp/ab_dm_fix
```

`scripts/rlc_replication_cost_check.sh` default OPS now includes
`main:grid_sampler_2d`; `nonzero_numpy` is intentionally left to an explicit
`OPS=...` because its 48 rows are slow to benchmark.

## 8. Files

| File | Change |
|---|---|
| `lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp` | reject narrowing load retags in memory-movement kernels |
| `docs/rlc_data_movement_load_narrowing_fix.md` | this note |
| `scripts/rlc_replication_cost_check.sh` | default OPS includes grid_sampler_2d |
