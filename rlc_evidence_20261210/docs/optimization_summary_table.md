# RLC 增强优化汇总（PPU，6 轮 A/B 实测）

对比口径：同一 build、同一 shape，`FLAGTREE_RLC_ENHANCE=0`（off）vs `=1`（on），
每行 6 轮 median。倍数 = off/on，>1 表示 on 更快。

## 汇总表（gated build `478fde9ad`，6 轮）

| 优化类别 | 应用芯片 | 应用算子 | 性能提升 |
| --- | --- | --- | --- |
| RLC增强 | PPU | perf_router_gemm | 1.01x-1.43x |
| RLC增强 | PPU | perf_sort | 1.04x-1.12x |
| RLC增强 | PPU | linalg_qr | 1.08x-1.09x |
| RLC增强 | PPU | indexer_k_quant_and_cache | 1.01x-1.06x |
| RLC增强 | PPU | addmm | 1.00x-1.06x（P2 Tier0，2 行） |
| RLC增强 | PPU | mm | 1.00x（消除 P2 的 27 行 slower） |
| RLC增强 | PPU | bmm | 1.00x（消除 P2 的 5/5 slower） |
| RLC增强 | PPU | any_dims | 1.00x（修复 -68.6% 回退） |

> 2026-12-10 更正：此前 mm 1.01-1.09x、bmm 1.01-1.05x、indexer 1.03-1.19x
> 是在含 `baseline_gate_bug` 的 build 上测的（A 侧被拖慢），已作废；
> gated 复测见 `verification/baseline_gate_bug.md`。

## 扩展候选（全量扫描，待当前 build 复核）

两套全量 run 的 `record` 都指向 `runs/ppu/all_1104/base`，rows 中没有 `replay_fallback`：

- `runs/ppu/all_1104/ab`：748 op、25,423 行、6-16 轮（Nov build）；
- `runs/ppu/all_1114/ab`：741 op、25,304 行、2-6 轮（Nov build）；
- `runs/ppu/full_1201/ab`：742 op、25,319 行，**全部 replay_fallback**（record 少了 `/base`），只用来看趋势。

A 组要求两个正确-record run 都为正、且至少一个 0 slower；B 组只在单次 run 出现。
数值来自 Nov build，当前 build 的 6 轮复核通过后才写进正式表。

#### A. 两次正确-record 全量 run 一致的候选（Nov build，推荐优先复核）

| 优化类别 | 应用芯片 | 应用算子 | 性能提升（候选） |
| --- | --- | --- | --- |
| RLC增强 | PPU | `perf_topk_sigmoid@topk_sigmoid` | 1.60x-2.47x（5 faster / 0 slower） |
| RLC增强 | PPU | `convert_indices_from_csr_to_coo@convert_indices_from_csr_to_coo` | 1.02x-1.90x（19 faster / 0 slower） |
| RLC增强 | PPU | `embedding_renorm_@embedding_renorm_` | 1.24x-1.50x（18 faster / 0 slower） |
| RLC增强 | PPU | `addmv@addmv` | 1.12x-3.38x（10 faster / 3 slower） |
| RLC增强 | PPU | `kron@kron` | 1.32x-1.76x（6 faster / 0 slower） |
| RLC增强 | PPU | `masked_select@masked_select` | 1.12x-2.01x（11 faster / 0 slower） |
| RLC增强 | PPU | `sparse_broadcast_to@sparse_broadcast_to` | 1.17x-1.65x（9 faster / 0 slower） |
| RLC增强 | PPU | `replication_pad3d@replication_pad3d` | 1.15x-2.02x（15 faster / 0 slower） |
| RLC增强 | PPU | `masked_scatter_backward@masked_scatter_backward` | 1.06x-1.54x（9 faster / 0 slower） |
| RLC增强 | PPU | `upsample_nearest_exact3d_backward@upsample_nearest_exact3d_backward` | 1.16x-1.68x（6 faster / 0 slower） |
| RLC增强 | PPU | `upsample_trilinear3d_backward@upsample_trilinear3d_backward` | 1.21x-1.56x（30 faster / 0 slower） |
| RLC增强 | PPU | `max_pool3d_with_indices@max_pool3d_with_indices` | 1.07x-1.49x（9 faster / 0 slower） |
| RLC增强 | PPU | `perf_max_pool3d@max_pool3d` | 1.06x-1.49x（9 faster / 0 slower） |
| RLC增强 | PPU | `max_pool2d_with_indices@max_pool2d` | 1.17x-1.43x（12 faster / 0 slower） |
| RLC增强 | PPU | `alpha_dropout_@alpha_dropout_` | 1.06x-1.49x（15 faster / 0 slower） |
| RLC增强 | PPU | `perf_fft@fft` | 1.13x-1.45x（10 faster / 0 slower） |
| RLC增强 | PPU | `isin_scalar_tensor@isin` | 1.09x-1.26x（6 faster / 0 slower） |
| RLC增强 | PPU | `col2im@col2im` | 1.01x-1.57x（10 faster / 0 slower） |
| RLC增强 | PPU | `rrelu_with_noise@rrelu_with_noise` | 1.01x-1.23x（13 faster / 0 slower） |
| RLC增强 | PPU | `beam_search_score@beam_search_score` | 1.12x-1.40x（15 faster / 0 slower） |
| RLC增强 | PPU | `rand_like@rand_like` | 1.04x-1.23x（31 faster / 0 slower） |
| RLC增强 | PPU | `perf_unique2@unique2` | 1.05x-1.27x（79 faster / 0 slower） |
| RLC增强 | PPU | `bernoulli_inplace@bernoulli` | 1.09x-1.19x（29 faster / 0 slower） |
| RLC增强 | PPU | `unique2@unique` | 1.07x-1.20x（7 faster / 0 slower） |
| RLC增强 | PPU | `randint_like@randint_like` | 1.10x-1.19x（29 faster / 0 slower） |
| RLC增强 | PPU | `standard_gamma@standard_gamma` | 1.07x-1.19x（15 faster / 0 slower） |
| RLC增强 | PPU | `nnpack_spatial_convolution@nnpack_spatial_convolution` | 1.03x-1.28x（8 faster / 0 slower） |
| RLC增强 | PPU | `log_normal_@log_normal_` | 1.05x-1.15x（15 faster / 0 slower） |
| RLC增强 | PPU | `reflection_pad2d_backward@reflection_pad2d_backward` | 1.06x-1.19x（14 faster / 0 slower） |
| RLC增强 | PPU | `topk_w8a16_fp8@topk_w8a16_fp8` | 1.04x-1.10x（8 faster / 0 slower） |
| RLC增强 | PPU | `embedding_bag_default@embedding_bag` | 1.01x-1.15x（29 faster / 0 slower） |
| RLC增强 | PPU | `flip@flip` | 1.01x-1.38x（14 faster / 2 slower） |
| RLC增强 | PPU | `rand@rand` | 1.04x-1.23x（30 faster / 1 slower） |
| RLC增强 | PPU | `dropout@dropout` | 1.02x-1.41x（39 faster / 1 slower） |
| RLC增强 | PPU | `uniform@uniform` | 1.07x-1.19x（12 faster / 1 slower） |
| RLC增强 | PPU | `batch_norm_with_update@batch_norm_with_update` | 1.08x-8.59x（13 faster / 1 slower） |
| RLC增强 | PPU | `native_batch_norm@batch_norm` | 1.01x-2.56x（14 faster / 1 slower） |

#### B. 单次扫描候选（口径较弱）

| 优化类别 | 应用芯片 | 应用算子 | 性能提升（候选） |
| --- | --- | --- | --- |
| RLC增强 | PPU | `post_layer_norm_residual@post_layer_norm_residual` | 1.01x-1.47x（13 faster / 1 slower） |
| RLC增强 | PPU | `ple_conv_perf@ple_conv` | 1.01x-1.47x（12 faster / 1 slower） |
| RLC增强 | PPU | `topk@topk` | 1.04x-1.19x（11 faster / 6 slower） |

### 复核命令（Tier0 结束后）

```bash
cd /workspace/zl_bench
python3 ab_run.py --record runs/ppu/all_1104/base \
  --ops-file /tmp/opencode/candidate_ops.txt \
  --dtypes "bfloat16 float16 float32" --rounds 6 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --a-name RLC-off --b-name RLC-on --busy-gpu ignore --op-timeout 1800 \
  --out /tmp/opencode/candidate_verify
python3 ab_compare.py /tmp/opencode/candidate_verify \
  --csv /tmp/opencode/candidate_verify/rows.csv
```

判定：`faster` 且 0 `slower` 的候选才转正；`addmv`/`kron`/`batch_norm`
等带 slower 的，需看 slower 行是否集中在与收益同一 shape。

## 数据来源（全部为 6 轮 median）

| 算子 | 样本 | 结果 | 最低 / 中位 / 最高 | 证据文件 |
| --- | ---: | --- | --- | --- |
| mm | 20 行（26 个曾慢 shape） | 14 faster / 0 slower / 2 same / 4 undec | +0.5% / +6.7% / +8.8% | `verification/mm_guard_result/mm_rows.csv` |
| addmm | Tier0 362 行 | 2 faster / 0 slower | 最高 +6.33% | `verification/tier0_full/rows.csv` |
| bmm | 5 行（曾慢 shape） | 3 faster / 1 same / 1 slower | +0.66% ~ +4.97%，另有 1 行 -7.6% | `verification/bmm_guard.md` |
| perf_router_gemm | 9 行 | 7 faster / 0 slower / 2 same | +1.3% / +11.8% / +42.7% | `verification/mm_guard_result/router_rows.csv` |
| indexer_k_quant_and_cache | 21 行 | 21 faster / 0 slower | +2.7% / +9.1% / +19.1% | `verification/mm_guard_result/indexer_rows.csv` |
| perf_sort | 3 行 | 3 faster | +4.81% / +11.86% / +12.86% | `verification/mm_guard_result/sort_rows.csv` |
| linalg_qr | 3 行 | 3 faster | +8.90% / +9.71% / +9.76% | `verification/mm_guard_result/qr_rows.csv` |
| any_dims | 1 行 | same（+0.05%） | 修复前 -68.6% | `verification/tier0_6r.md` |

## RLC增强包含的改动

- RemoveLayoutConversions 增强，消除冗余 layout convert（寄存器重排/共享
  内存往返），并保留 one-shot coalesced store 的布局；
- reduce/scan 候选剪枝，避免 reduce 轴单线程化（`threadsPerWarp[axis] >= 16`）；
- duplicable-load remat 限定在 MMA 函数，避免 small-component 把地址链
  复制成 `[1,32]` 后被 TLE 选中。

对应提交 `9b1cb348f`（P0/P1/P2）、`677e07f6a`（bmm）、`bd1fd75bb`（mm）。

## 限制

- 仍保持 RLC 默认关闭，最终验收以完整 6 轮 Tier0 为准。
- 已知接受限制（不在表中）：conv2d 3 行、topk 3 行、flash_mla 5 行、
  chunk_gdn2 1 行小幅回退，见 `verification/remaining_limitations.md`。
- addmm 仅 2/362 行提升；bmm 仍剩 1 行 -7.6%。
