# RLC `mv` reduce-layout fix

This note records the `mv` regression analysis and fix. It is the second RLC
change on top of `453f0e5ba` (the replication cost model / downstream memory
vector fix). The report tooling change in zl_bench is separate:

- zl_bench `f1d459d` prints the FlagTree / FlagGems / FlagGems-vllm checkout
  commits at the start of every `ab_compare_result`.

## 1. Symptom

From `runs/ppu/1127_1027_recheck`, with `gate=changed`:

```
main:mv@mv   15 rows  1 slower 14 same
mv torch.float16 #1 [256, 256] x [256]   -12.5%  p=0.005
```

`mv` is a key op (`ops/key_ops_ppu.txt`, `ops_need_to_recheck_key_ppu`,
`ops/small/pad_circular_combinations_mv`), and this was the only key op with a
>10% RLC regression. The same row was already slow in branch0 / branch1
(-11.6% / -13.0%), so it was a pre-existing RLC problem, not caused by
`453f0e5ba`.

## 2. What the kernel does

`mv` uses the PPU GEMV kernel. For the slow row it selects
`gemv_kernel_ppu/BK512_w4s3` (`BLOCK_K=512`, `BLOCK_M=2`, `num_warps=4`).

The loop carries:

- A tile: `2x512`
- X vector: `1x512` (a single row, broadcast across the 2 A rows)
- accumulator: `2xf32`

The fast layout puts the loop compute in the **X layout**:

```mlir
#blocked = [1,4]/[1,32]/w[1,4]/o[1,0]   // X
#blocked1 = [1,8]/[1,32]/w[2,2]/o[1,0]  // A
```

## 3. RLC decision flow

The relevant phase is `LayoutPropagation::resolveConflicts()`, not the small
component cost model. For each value used by a `tt.reduce` / `tt.scan`, RLC
collects candidate encodings and keeps the one with the **fewest warps along the
reduce axis**:

```cpp
fewestWarps = min(fewestWarps, warps[axis]);
keep if warps[axis] <= fewestWarps;
```

For `mv` the reduce is `axis = 1` and the candidates are:

| candidate | warpsPerCTA | warps on reduce axis (dim 1) | dim 0 warps |
|---|---|---:|---:|
| `[1,4]/[1,32]/w[1,4]` | `[1,4]` | 4 | 1 |
| `[1,8]/[1,32]/w[2,2]` | `[2,2]` | 2 | 2 |

The old rule keeps `[2,2]` because it has only 2 warps on the reduce axis. But
dim 0 of the loop-carried X is **1**, and `sizePerThread[0] * threadsPerWarp[0]
= 1`, so the second warp on dim 0 cannot widen anything: it only duplicates X.
The loop-body local loads then become:

```mlir
// before the fix: loop compute in [2,2]
%a_80 = local_load ... -> tensor<2x512xf16, #blocked1>   // [2,2]
%x_83 = local_load ... -> tensor<1x512xf16, #blocked1>   // [2,2], X duplicated
%acc = mulf %a, %x_broadcast : tensor<2x512xf32, #blocked1>
```

X's per-thread elements go from 4 to 8 and the 2nd row warp loads the same X
again. That is the regression.

Debug trace before the fix (`RLC_DEBUG=1`):

```text
[rlc] rc drop 1 reduce-axis candidate(s) with warpsPerCTA[1] > 2
      from %53 = arith.mulf ... tensor<2x512xf32, #blocked [1,8]/w[2,2]>
[rlc-remat-load] enter ptr=<block argument> tensor<1x512x!tt.ptr<f16>>
      cur=b[1,4]/t[1,32]/w[1,4] tgt=b[1,8]/t[1,32]/w[2,2]
```

## 4. Approaches tried and rolled back

Three earlier attempts fixed the visible 1x512 layout but not the benchmark, or
were too broad:

1. **Reject the bad proposal in `commitIfProfitable`** when a proposal value's
   target layout replicated a 1-D/size-1 value. It rejected the loop-body
   `arith.extf` proposal, but the loop layout is chosen earlier by
   `resolveConflicts`; the final loop body still used `[2,2]`.
2. **Reject the retag in `getRematerializableSlice` / `isDuplicableLoadInEncoding`**
   for load/local_load targets. This is the right place for a normal remat root,
   but the `mv` loop body is not a duplicable-load root; the loop layout had
   already been selected. Performance stayed at -12.4%.
3. **Drop all `[2,2]` candidates for a 1x512 value up front.** This removed the
   wrong candidate but also removed legitimate layouts for other values; it did
   not change the loop layout choice and risked other kernels.

The common mistake was looking at the *value* being retagged. `mv`'s problem is
the `tt.reduce` **candidate ranking**: the reduce-axis rule selected `[2,2]`,
and the loop body followed that layout. The fix therefore belongs in that rule,
not in a per-value guard.

## 5. Fix

One local helper in `RemoveLayoutConversions.cpp`:

- `loopCarriesSizeOneValue(value)` — true when the enclosing `scf.for` carries
  any tensor with a size-1 dimension.

The replication arithmetic is stated in the helper's comment: for the X
candidate, dim 0 has shape 1 and `sizePerThread[0] * threadsPerWarp[0] = 1`, so
the second warp on dim 0 cannot widen X; it only duplicates it.

In `resolveConflicts`, the reduce-axis rule becomes:

```cpp
bool avoidReplication = loopCarriesSizeOneValue(value);
unsigned wanted = avoidReplication ? mostWarps : fewestWarps;
keep if warps[axis] >= wanted  // avoidReplication
     or warps[axis] <= wanted; // normal case
```

So for a loop carrying a size-1 tensor, RLC now prefers **more** warps on the
reduce axis, which keeps X's dim-0 warp count at 1 and avoids duplicating X.
This is deliberately narrow: it only changes the reduce/scan candidate choice,
and only when the loop actually carries a size-1 tensor.

Debug trace after the fix:

```text
[rlc] rc drop 1 reduce-axis candidate(s) with warpsPerCTA[1] >= 4
      from %58 = arith.mulf ... tensor<2x512xf32, #blocked [1,4]/w[1,4]>
```

## 6. IR before / after

`r1_*/main/mv/ttgir/256x256/gemv_kernel_ppu/BK512_w4s3.ttgir`

### Before

```mlir
#blocked  = [1,4]/[1,32]/w[1,4]   // global X load
#blocked1 = [1,8]/[1,32]/w[2,2]   // A load and loop compute

%a_80 = local_load ... -> tensor<2x512xf16, #blocked1>
%x_83 = local_load ... -> tensor<1x512xf16, #blocked1>   // X duplicated
%acc = mulf ... : tensor<2x512xf32, #blocked1>
```

### After

```mlir
#blocked  = [1,4]/[1,32]/w[1,4]   // global X load and loop compute
#blocked1 = [1,8]/[1,32]/w[2,2]   // A load

%a_80 = local_load ... -> tensor<2x512xf16, #blocked>
%x_83 = local_load ... -> tensor<1x512xf16, #blocked>    // one warp per X row
%acc = mulf ... : tensor<2x512xf32, #blocked>
```

For the slow row, FlagTree A (RLC off) and B (RLC on) now have the same
layout set and the same loop-body local-load encodings. The remaining TTGIR
difference is only operand constant ordering / loc numbering.

## 7. Performance

`mv` fp16 `[256,256] x [256]`:

| run | rounds | median A (ms) | median B (ms) | gap | verdict |
|---|---:|---:|---:|---:|---|
| 1127 before fix | 6 | 0.0019065 | 0.0021600 | **-12.5%** | slower |
| after fix (run 1) | 12 | 0.0019065 | 0.0017245 | **+10.6%** | faster, p=0.0009 |
| after fix (run 2) | 12 | 0.0018870 | 0.0017620 | **+7.1%** | undecided, p=0.065 |

Both post-fix runs are no longer slower; the direction is consistently positive.
The magnitude varies with the small kernel's run-to-run noise.

All-dtype A/B (`main:mv main:combinations main:pad_circular`, 6 rounds):

```
main:combinations@combinations   21 rows  21 same
main:mv@mv                       15 rows  14 same, 1 undecided
main:pad_circular@pad_circular   15 rows  15 same
```

The `mv` undecided row is the same `[256,256]` fp16 row; with 12 rounds it is
+7.1% / +10.6% as above.

### Regression sample (bfloat16, 176 rows)

```
main:mv@mv                 4 same, 1 undecided
main:combinations          7 same
main:pad_circular          5 same
main:segment_reduce       25 same
main:topk                  5 faster, 8 same, 1 undecided
main:aminmax               3 faster, 44 same, 1 undecided
main:any / main:all        1 faster / 2 slower / 14 same  (pre-existing)
main:any_dims              2 faster / 3 slower / 6 same   (pre-existing)
main:conv_tbc              5 slower                      (pre-existing)
main:addmv                 3 faster / 1 slower / 1 same   (pre-existing wide shape)
```

No new regression was observed from this rule; the slow rows are the same
pre-existing 1127 patterns. The rule does not affect `combinations` or
`pad_circular` (they have no reduce/scan loop in this shape).

## 8. Impact and rollback

- **Scope**: only `resolveConflicts` reduce/scan candidate pruning, and only
  when the loop carries a tensor with a size-1 dimension. No new pass, no
  proposal/cost-model phase, no op-name special case.
- **Expected reuse**: GEMV/GEMM-style loops with a broadcast row vector (`mv`,
  `addmv`, potentially router/GEMM epilogues). Reduction kernels without a
  size-1 loop operand keep the old "fewest reduce-axis warps" behavior.
- **Rollback**: revert the `mv` commit. The previous behavior is exactly the
  original reduce-axis rule; the zl_bench checkout-lines change is independent.

## 9. Reproduction

```bash
# zl_bench report header now includes the three checkouts
cd /workspace/zl_bench
python ab_compare.py /tmp/opencode/ab_final_mv | head

# focused mv A/B
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:mv \
  --out /tmp/ab_mv_fix \
  --rounds 6 --min-rounds 6 --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1

# after 6 rounds, add 6 for the small `mv` row
python ab_run.py ... --out /tmp/ab_mv_fix --add-rounds 6
python ab_compare.py /tmp/ab_mv_fix
```

`scripts/rlc_replication_cost_check.sh` now includes `main:mv` in its default
OPS, so `OPS` can be left unset for the three-op regression check.

## 10. Files

| File | Change |
|---|---|
| `lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp` | reduce-axis candidate inversion for size-1 loop operands |
| `docs/rlc_mv_reduce_layout_fix.md` | this note |
| `scripts/rlc_replication_cost_check.sh` | default OPS includes `main:mv` |
| zl_bench `ab_compare.py` (`f1d459d`) | checkout commits at the top of reports |
