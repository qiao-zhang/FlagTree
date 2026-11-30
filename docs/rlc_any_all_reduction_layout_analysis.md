# RLC `any` / `all` / `any_dims` analysis (deferred)

This note records why the `any` / `all` / `any_dims` regressions were **not**
shipped as a small patch. The attempts were rolled back; the final code on this
branch remains at `188b651b3` (dstack load-reorder fix).

## 1. Current data

`1127_1811_recheck_166dd128`, `gate=changed`, slower rows:

| op | slower rows | worst | median | total |
|---|---:|---:|---:|---:|
| `any_dims` | 15 | -75.5% | -41.4% | 529% |
| `any` | 8 | -34.5% | -8.1% | 76% |
| `any_dim` | 7 | -34.5% | -10.0% | 75% |
| `all` | 5 | -10.8% | -10.0% | 37% |
| `all_dim` | 6 | -10.8% | -6.2% | 36% |

The worst rows:

```text
any_dims [100,256,100], dim=[0,1]   bf16 -75.5%, fp32 -69.6%, fp16 -66.2%
any/all  [64,512,512], dim=1        ~-10%
any      [64,4096,64], bool         -34.5%
```

## 2. `any` / `all`: the slow kernel is the reduction kernel

At first the `_copy_kernel_kernel_rank_3` looked responsible because its
TTGIR merges the load into the store layout:

```mlir
// A (copy kernel)
#blocked  = [1,1,1]/[1,1,32]/w[1,1,4]/o[0,1,2]   // load
#blocked1 = [1,1,4]/[1,1,32]/w[1,1,4]/o[2,0,1]   // store
1 convert

// B
#blocked = [1,1,4]/[1,1,32]/w[1,1,4]/o[2,0,1]    // load + store
0 convert
```

But `RLC_DEBUG=2` shows the timed load that matters is in the **reduction
function**:

```text
[rlc-rewrite-load] memmove=0
  cur=b[1,1]/t[8,4]/w[1,4]/o[0,1]
  tgt=b[1,1]/t[32,1]/w[4,1]/o[1,0]
```

`memmove=0` because the function contains `tt.reduce` (`functionHasComputeAnchors`
returns true). The global load-reorder guard from dstack only applies to
`memoryMovementOnly`, so it does not cover this kernel.

The reduction input load is retagged from a 2-D row layout to the reduce-result
layout:

- current: `b[1,1]/t[8,4]/w[1,4]/o[0,1]`
- target: `b[1,1]/t[32,1]/w[4,1]/o[1,0]`

This is the same class as `any_dims`: the reduction input tile changes its
memory/thread order. The copy kernel's merge is real but secondary.

## 3. `any_dims`: reduction input tile transposed

For `[100,256,100]`:

**RLC off**

```mlir
#blocked  = [1,1]/[32,1]/w[1,8]/o[0,1]   // input tile
#blocked1 = [1]/[32]/w[8]/o[0]
convert 数：2
```

**RLC on**

```mlir
#blocked  = [1,1]/[1,32]/w[1,8]/o[1,0]
#blocked1 = [1,1]/[32,1]/w[1,8]/o[0,1]
#blocked2 = [1,1]/[32,1]/w[8,1]/o[0,1]
#blocked3 = [1]/[32]/w[8]/o[0]
convert 数：4
```

RLC moves the input tile from "threads along the row" to "threads along the
contiguous dimension", adds two converts and two encodings, and the reduction
then has to reconcile the transposed input with the reduce result.

## 4. Attempts and why they were rolled back

1. **Extend the dstack load-reorder guard to all functions**
   - Only worked for `memoryMovementOnly`; `any/all` reduction functions have
     `memmove=0`, so the guard did not fire.
2. **Extend it to loads feeding a reduce/scan (`feedsReductionOrScan`)**
   - The load was still not the value whose encoding changes at rewrite time;
     performance stayed at 1 faster / 2 slower, worst -11%.
3. **Drop reordered candidates for values feeding reduce/scan in
   `resolveConflicts`**
   - No observable change. The controlling layout comes from the reduction
     candidate/component resolution, not from the direct load's candidate set.

These attempts are the reason no code is committed for any/all in this round:
they add logic without fixing the benchmark.

## 5. What a real fix needs

A reduction-specific layout rule, not a load rewrite guard:

- identify the reduce/scan input tile (and the broadcast operand of its
  producer, e.g. `any_dims`);
- compare the current vs target **memory order and thread distribution**, not
  only `sizePerThread`;
- consult `AxisInfo` for real contiguity along the reduced dimension;
- keep the reduce result layout consistent with the input layout so that no
  "transpose input + reduce + convert back" chain is created;
- verify `any`, `all`, `any_dim`, `any_dims`, `all_dim`, and `segment_reduce`
  together.

Estimated:

- **50~100 lines** in `resolveConflicts` / reduction candidate resolution;
- risk **medium-high** because it affects the entire reduction family;
- high ROI (any_dims alone is 15 rows with a -75% worst row).

## 6. Status

- `dstack` and `grid_sampler` fixes remain in place.
- `any` / `all` / `any_dims` stay as a dedicated reduction-layout project.
- The latest full A/B (`1127_1811`) shows no regression from the dstack/grid
  changes; the any/all numbers above are pre-existing.

## 7. Reproduction of the analysis

```bash
cd /workspace/zl_bench
python ab_run.py \
  --record runs/ppu/all_1104/base \
  --ops main:any main:all main:any_dims \
  --out /tmp/ab_any_all \
  --rounds 6 --min-rounds 6 --dtypes bfloat16 --metrics latency \
  --a-pythonpath /tmp/rlc_replication_cost_pkg \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-pythonpath /tmp/rlc_replication_cost_pkg \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1

python ab_compare.py /tmp/ab_any_all
```

Then inspect `r1_b/main/any/ttgir/.../_copy_kernel_kernel_rank_3/*.ttgir`
and `r1_b/main/any_dims/ttgir/.../_any_dims_kernel_o1_r1/*.ttgir` against
the `r1_a` side.
