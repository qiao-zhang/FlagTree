# Tier0 后的计时计划（离线候选）

前提：**convert_layout 数量不是性能结论**。本表是离线 `ir_gate` 的候选分类，
只用于排优先级；最终以正确 record 的 A/B 计时为准。

数据：`offline_ir_gate_scan/all_ops_timing_candidates.tsv`（227 个 changed
变体，含受影响的 benchmark 行）。

## 汇总

| op | changed 变体 | convert 变化 | 布局变化性质 | 受影响行 |
| --- | ---: | --- | --- | ---: |
| any_dims | 14 | 8×(-2), 6×0 | 去掉 1D 布局/顺序 | 14 |
| upsample_bicubic2d_backward | 12 | 11×(-1), 1×(-5) | 减少 convert | 12 |
| convolution_backward | 130 | 106×0, 12×(-1), 4×(+3), 6×(+5), 2×(+6) | 主链 [1,32]、offset 小 convert | 130 |
| isin | 15 | 15×0 | hist `spt 1→4/8` | 14 |
| unique2 | 27 | 27×0 | 顺序/reorder | 26 |
| quantile | 19 | 19×0 | hist `spt 1→4` | 18 |
| embedding_renorm_ | 10 | 10×0 | hist `spt 1→2` | 10 |

按性质判断：

- `any_dims`、`upsample` 的 convert 减少 + 布局简化，**大概率是收益**；
- `isin`/`quantile`/`embedding` 的 `compute_global_hist_kernel` 把
  `sizePerThread` 从 1 提到 2/4/8，线程分布不变，属于更宽的 per-thread
  向量化，**大概率中性到收益**；
- `unique2` 只是 order/reorder，需要计时确认；
- `convolution_backward` 的 12 个正增量变体最不确定：完整 pipeline 只多
  5 个 `16x1xi32` 小索引 convert，主链改成 `[1,32]`（dim1 连续、reduce 轴
  128 lane），**可能更快也可能更慢**。

## 优先级

### P0：conv 的 12 个正增量变体

20 个受影响行（全部 `torch.float64`，input8..input47），清单
`offline_ir_gate_scan/conv_positive_rows.tsv`。

```bash
cd /workspace/zl_bench
python3 ab_run.py --record runs/ppu/all_1104/base/main/convolution_backward \
  --ops main:convolution_backward@convolution_backward --dtypes float64 --rounds 3 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --busy-gpu ignore --op-timeout 1200 --out /tmp/conv_backward_timing
```

判定：如果 B 持平或更快，保留现状；如果 B 明显更慢，再做 stage/global
布局一致性，而不是 per-proposal convert 预算。

### P1：isin / quantile / embedding 的 hist spt 变化

这三个的 `compute_global_hist_kernel` 都是 `spt 1→2/4/8`，线程仍是
`tpw=[1,32]`。优先测 hist kernel 对应的行（`all_ops_timing_candidates.tsv`
的 `affected_rows` 列）。

```bash
# 以 isin 为例；dtype 按候选行里的 dtype
python3 ab_run.py --record runs/ppu/all_1104/base/main/isin \
  --ops main:isin@isin --dtypes int32 --rounds 3 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --busy-gpu ignore --op-timeout 1200 --out /tmp/isin_timing
```

### P2：unique2 的 order/reorder

```bash
python3 ab_run.py --record runs/ppu/all_1104/base/main/unique2 \
  --ops main:unique2@unique2 --dtypes int32 --rounds 3 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --busy-gpu ignore --op-timeout 1200 --out /tmp/unique2_timing
```

### P3：any_dims / upsample 的快速确认

convert 已经减少/布局简化，测 1~3 轮确认没有副作用即可。

## 第二批扩展扫描（8 个 severe op）

在第一批 7 个算子之外，又扫了 sort/linalg/sparse 家族的 8 个 op：

| op | changed | convert 变化 | 性质 | 受影响行 |
| --- | ---: | --- | --- | ---: |
| linalg_qr_out | 235 | 209×(-1), 2×(-3), 4×(-4), 20×0 | 与 QR 同族，减少 convert | 100 |
| linalg_lu_solve | 31 | 12×(-2), 19×0 | 减少 convert | 16 |
| lu_solve | 18 | 7×(-2), 2×(-1), 9×0 | 减少 convert | 10 |
| sparse_semi_structured_linear | 6 | 3×(-1), 3×0 | 减少 convert | 9 |
| isin_scalar_tensor | 15 | 2×(-1), 13×0 | 减少 convert | 14 |
| argsort | 248 | 248×0 | 纯布局/order 变化 | 64 |
| nonzero_numpy | 25 | 19×0, **6×(+1)** | 64x64，主链 `spt 8→1` + 8KB convert | 48 |
| sparse_semi_structured_mm | 3 | 2×0, **1×(+1)** | float32 版 rank-changing 布局 | 12 |

判断：

- `linalg_qr_out`/`linalg_lu_solve`/`lu_solve`/`sparse_linear`/`isin_scalar`
  都是 convert 减少，**大概率是收益**，计时确认即可；
- `argsort` 是 248 个纯 order 变化，属于 sort 家族，需重点计时；
- `nonzero_numpy` 的 +1 是 `nonzero_single_kernel` 64x64：主链从 `spt=8`
  变 `spt=1`，`vals` 8KB bf16 convert；可能是 scatter 输出需要的窄布局，
  也可能是向量化损失，**必须实测**；
- `sparse_mm` 的 +1 是 float32 版把 2D 布局变成 3D `[1,1,8]`，可能是有意
  的 rank 适配，也可能是回退，**必须实测**。

### P1b：flash_mla

- 单变体（穷尽），5 个 bf16 行（1024/2048/4096/8192/16384）；
- convert 从 7 到 9，**净 +2 都是 `64x1xi32` 小索引**（各 256 B）；
- 大的 `64x512xbf16` convert 在 base/new 都存在，数量不变；
- 主布局有变化，按性质偏中性/小代价，但它是 top severe op，仍需计时。

```bash
python3 ab_run.py --record runs/ppu/all_1104/base/main/flash_mla \
  --ops main:flash_mla@flash_mla --dtypes bfloat16 --rounds 3 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --busy-gpu ignore --op-timeout 1200 --out /tmp/flash_mla_timing
```

## 全 op 扫描的正增量：按 convert 张量尺寸分类

对 14 个 `conv_gt0` op 做了全变体深扫，按新增 convert 的张量类型分两类：

**A. 只有小索引 convert（代价低，优先快速确认）**

| op | 新增 convert |
| --- | --- |
| `flash_mla` | 2 × `64x1xi32`（256B） |
| `flash_attn_varlen_opt_func` | 4 × `64x1xi64`（512B） |
| `convolution_overrideable` | 1 × `256x1xi32`（1KB） |
| `perf_adaptive_avg_pool2d(_out)` | `64x1xi32` + `64xf32` |
| `slow_conv2d_backward` | `1x32/1x64xi32` |
| `topk_w8a16_fp8` | 4 × `512xi16` + 3 × `512xi1` |
| `smm` | `1024xi64`（8KB）+ `1024xi1` |
| `qwen4_qsa_mqa_paged_dot_vs_vendor` | 1 个（小） |

**B. 含大/中张量 convert（重点计时）**

| op | 新增 convert |
| --- | --- |
| `sparse_semi_structured_addmm` | 4 × `32x32xf32/f16/bf16`（约 4KB/个）+ mask |
| `weight_int4pack_mm` | `64x64xf32/bf16/f16` 输出 convert + 3 × `32x1xi32` |
| `slow_conv_transpose2d` | 9 × `256x32xi1` / 25 × `256x16xi1` → `#mma`（mask 转 MMA） |
| `perf_fused_recurrent_gated_delta_rule` | `128x32xbf16`（8KB）+ 3 × `128xbf16` |

处理原则：

- A 类 convert 很小，按性质大概率不是回退；仍要计时确认，但优先级低于 B 类。
- B 类含 4KB~16KB 的 shared round trip 或 mask→MMA，可能显著；先测 B 类，
  再决定是否需要 stage/global 布局约束。
- `slow_conv_transpose2d` 同时删掉了大量 `arith.andi/cmpi/expand_dims`，
  可能是“把 mask 计算移到 MMA”的收益，不能只看 +9 convert。

## 判定与记录

每个 op 记录：

- A/B median、gap、p、verdict（≥3 轮，最好 6 轮）；
- 对应的 cache hash / TTGIR；
- 如果 B 更慢，再看是 convert 代价、shared 增加，还是 access 变差；
- 如果 B 更快，把该布局变化加入正向样本，避免后续 guard 误杀。

## 重要限制

- 本表来自 `--stage ttgir` 的离线重编译，不含最终 hgbin/SASS；
- 没有 GPU 时间、shared/occupancy；
- 所有“likely win”都只是性质判断，不是结论。
