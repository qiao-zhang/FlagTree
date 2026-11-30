# RLC data-movement load reorder fix (`dstack`)

This note records the `dstack` regression fix. It extends the load-narrowing
rule from `166dd128f`.

## 1. Symptom

From `runs/ppu/1127_1027_recheck` and confirmed in `1127_1811_recheck`:

```
main:dstack_perf@dstack
[4096,4096] x 3 tensors, bf16/fp16/fp32:  -50.9% / -50.8% / -28.7%
```

`dstack` is a pure copy/concat kernel (`functionHasComputeAnchors()` is false),
so it is in the `memoryMovementOnly` path.

## 2. Root cause: the load is reordered, not narrowed

For the 4096x4096 case, `_dstack_token_kernel/w2s3__bf16.ttgir`:

**RLC off**

```mlir
#blocked  = [1,2]/[8,4]/w[2,1]/o[1,0]   // store
#blocked1 = [1,1]/[32,1]/w[2,1]/o[0,1]  // load

%v0 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked1>
%v1 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked1>
%v2 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked1>
%v3 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked1>
%6  = convert_layout %value : #blocked1 -> #blocked
tt.store %5, %6, ... : tensor<256x8x!tt.ptr<bf16>, #blocked>
```

**RLC on before fix**

```mlir
#blocked = [1,2]/[8,4]/w[2,1]/o[1,0]   // load and store share this
%v0 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked>
...
tt.store %5, %value, ... : tensor<256x8x!tt.ptr<bf16>, #blocked>
```

RLC removed the last convert by moving the **load** from the row layout
`[1,1]/[32,1]/o[0,1]` to the store layout `[1,2]/[8,4]/o[1,0]`.

The earlier narrowing guard only compares `getContigAlongMemoryOrder()`, which
is `sizePerThread` along the fastest dimension. Both layouts have
`sizePerThread = 1` there, so the guard did not fire. What actually changes is
the **memory order / thread distribution**:

- load: threads run along dim 0 (`order=[0,1]`), 32 lanes per row
- store layout: threads run along dim 1 (`order=[1,0]`), 8 lanes per row and
  2 rows per warp

For a row-major copy, the store layout is fine for the store but makes the load
requests span different rows, losing coalescing. The convert was cheaper than
the worse load.

## 3. Fix

Extend the existing load guard in `commitIfProfitable` (only for
`memoryMovementOnly`) to reject a load retag when either:

1. the target per-thread memory vector is narrower (`getContigAlongMemoryOrder`
   decreases), or
2. the target changes `getOrderForMemory` (the memory-order/thread distribution).

```cpp
bool narrower = getContigAlongMemoryOrder(targetType) <
                getContigAlongMemoryOrder(currentType);
bool reorders = getOrderForMemory(targetType) !=
                getOrderForMemory(currentType);
if (!narrower && !reorders)
  continue;
return false;   // reject
```

The debug line becomes:

```text
[rlc] reject reordered load retag: %v0 = tt.load ... (1 -> 1)
```

## 4. IR after fix

For the same `dstack` kernel, RLC on now matches RLC off:

```mlir
#blocked  = [1,2]/[8,4]/w[2,1]/o[1,0]   // store
#blocked1 = [1,1]/[32,1]/w[2,1]/o[0,1]  // load

%v0 = tt.load ... : tensor<256x8x!tt.ptr<bf16>, #blocked1>
...
%6  = convert_layout %value : #blocked1 -> #blocked
tt.store %5, %6, ... : tensor<256x8x!tt.ptr<bf16>, #blocked>
```

The load keeps its coalesced order and the single convert remains.

## 5. Results

### dstack

All dtypes, 6 rounds:

```
main:dstack_perf@dstack   12 rows
faster 2, slower 3, same 7
```

The important 4096x4096 row:

| dtype | before | after |
|---|---:|---:|
| bf16 | -50.9% | **-3.4%** |
| fp16 | -50.8% | **-3.2%** |
| fp32 | -28.7% | **-0.5%** |

The remaining fp32 `[64,64]` row is **-7.1%** on a 0.002 ms kernel; the three
large rows are no longer catastrophic. This is a useful trade: the previous
-50% is gone, and the only new slow row is a tiny copy.

### Regression sample

bf16 A/B for the affected families:

```
main:combinations          7 same
main:grid_sampler_2d       4 same
main:im2col               16 rows: 10 faster, 0 slower, 4 same, 2 undecided
main:pad_circular          5 same
main:mv                    5 same
main:nonzero_numpy         4 faster, 0 slower, 2 same, 2 undecided
```

`im2col` and `nonzero_numpy` improve or stay flat; there is no new regression in
the tested set. `combinations` and `grid_sampler` keep their fixed behavior.

## 6. Impact and rollback

- **Scope**: one extra condition in the existing `memoryMovementOnly` load
  check. No new pass, no cost model, no op-name special case.
- **Expected reuse**: stack/copy/concat kernels where RLC tries to remove a
  load-to-store convert by adopting the store layout (`dstack`, `nonzero`,
  `im2col`-like gather).
- **Not covered**: store-side narrowing (`nonzero_numpy` remaining rows).
- **Rollback**: remove the `reorders` term; the earlier narrowing-only guard
  (`166dd128f`) remains.

## 7. Reproduction

```bash
cd /workspace/zl_bench
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:dstack_perf main:grid_sampler_2d main:combinations main:im2col \
  --out /tmp/ab_dstack_fix \
  --rounds 6 --min-rounds 6 --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1

python ab_compare.py /tmp/ab_dstack_fix
```

## 8. Files

| File | Change |
|---|---|
| `lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp` | reject reordered load retags in memory-movement kernels |
| `docs/rlc_data_movement_reorder_load_fix.md` | this note |
