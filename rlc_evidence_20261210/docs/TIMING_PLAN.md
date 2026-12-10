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
