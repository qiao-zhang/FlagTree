# RLC 增强优化汇总（PPU，6 轮 A/B 实测）

对比口径：同一 build、同一 shape，`FLAGTREE_RLC_ENHANCE=0`（off）vs `=1`（on），
每行 6 轮 median。倍数 = off/on，>1 表示 on 更快。

## 汇总表

| 优化类别 | 应用芯片 | 应用算子 | 性能提升 |
| --- | --- | --- | --- |
| RLC增强 | PPU | mm | 1.01x-1.09x |
| RLC增强 | PPU | addmm | 1.00x-1.06x |
| RLC增强 | PPU | bmm | 1.01x-1.05x |
| RLC增强 | PPU | perf_router_gemm | 1.01x-1.43x |
| RLC增强 | PPU | indexer_k_quant_and_cache | 1.03x-1.19x |
| RLC增强 | PPU | perf_sort | 1.05x-1.13x |
| RLC增强 | PPU | linalg_qr | 1.09x-1.10x |
| RLC增强 | PPU | any_dims | 3.2x（0.31x→1.00x，回退修复） |

## 扩展候选（全量 742-op 扫描，待正确 record 复核）

来源：`runs/ppu/full_1201/ab/rows.csv`（742 op、25,319 行、6-10 轮，build `65e1fc156`）。**该 run 全部走 `replay_fallback`**（record 根目录少了 `/base`），A/B 两侧各自现场 autotune，不是“同一 config 只切 RLC”；以下数字只作候选，正式表需在当前 build 上用正确 record 复测。

### 主流/关键算子候选

| 优化类别 | 应用芯片 | 应用算子 | 性能提升（候选） |
| --- | --- | --- | --- |
| RLC增强 | PPU | `addmv@addmv` | 1.57x-3.40x（10 faster / 2 slower） |
| RLC增强 | PPU | `weight_int4pack_mm@weight_int4pack_mm` | 1.01x-1.28x（19 faster / 4 slower） |
| RLC增强 | PPU | `topk_w8a16_fp8@topk_w8a16_fp8` | 1.04x-1.10x（8 faster / 0 slower） |
| RLC增强 | PPU | `post_layer_norm_residual@post_layer_norm_residual` | 1.06x-1.47x（13 faster / 2 slower） |
| RLC增强 | PPU | `topk@topk` | 1.04x-1.19x（11 faster / 6 slower） |

### 非关键算子候选（增益较大的前 28 个）

| 优化类别 | 应用芯片 | 应用算子 | 性能提升（候选） |
| --- | --- | --- | --- |
| RLC增强 | PPU | `convert_indices_from_csr_to_coo@convert_indices_from_csr_to_coo` | 1.01x-1.89x（19 faster / 0 slower） |
| RLC增强 | PPU | `masked_select@masked_select` | 1.12x-2.01x（11 faster / 0 slower） |
| RLC增强 | PPU | `sparse_broadcast_to@sparse_broadcast_to` | 1.17x-1.57x（7 faster / 0 slower） |
| RLC增强 | PPU | `replication_pad3d@replication_pad3d` | 1.15x-2.03x（13 faster / 0 slower） |
| RLC增强 | PPU | `masked_scatter_backward@masked_scatter_backward` | 1.06x-1.51x（9 faster / 0 slower） |
| RLC增强 | PPU | `upsample_nearest_exact3d_backward@upsample_nearest_exact3d_backward` | 1.16x-1.70x（6 faster / 0 slower） |
| RLC增强 | PPU | `upsample_trilinear3d_backward@upsample_trilinear3d_backward` | 1.21x-1.56x（30 faster / 0 slower） |
| RLC增强 | PPU | `flip@flip` | 1.01x-1.38x（14 faster / 0 slower） |
| RLC增强 | PPU | `max_pool2d_with_indices@max_pool2d` | 1.01x-1.38x（11 faster / 0 slower） |
| RLC增强 | PPU | `alpha_dropout_@alpha_dropout_` | 1.06x-1.49x（15 faster / 0 slower） |
| RLC增强 | PPU | `sparse_semi_structured_addmm@sparse_semi_structured_addmm` | 1.04x-1.42x（12 faster / 0 slower） |
| RLC增强 | PPU | `rrelu_with_noise_inplace@rrelu_with_noise` | 1.02x-1.26x（13 faster / 0 slower） |
| RLC增强 | PPU | `rand@rand` | 1.10x-1.23x（28 faster / 0 slower） |
| RLC增强 | PPU | `dropout@dropout` | 1.02x-1.45x（39 faster / 0 slower） |
| RLC增强 | PPU | `max_pool2d_backward@max_pool2d` | 1.10x-1.37x（9 faster / 0 slower） |
| RLC增强 | PPU | `batch_norm_with_update@batch_norm_with_update` | 1.03x-8.53x（14 faster / 0 slower） |
| RLC增强 | PPU | `native_batch_norm_legit_no_stats_out@native_batch_norm_legit` | 1.03x-2.82x（6 faster / 0 slower） |
| RLC增强 | PPU | `_batch_norm_impl_index@batch_norm_impl_index` | 1.04x-2.61x（9 faster / 0 slower） |
| RLC增强 | PPU | `native_batch_norm@batch_norm` | 1.05x-2.61x（9 faster / 0 slower） |
| RLC增强 | PPU | `ple_conv_perf@ple_conv` | 1.01x-1.47x（12 faster / 0 slower） |
| RLC增强 | PPU | `bernoulli_inplace@bernoulli` | 1.11x-1.19x（28 faster / 0 slower） |
| RLC增强 | PPU | `randint_like@randint_like` | 1.11x-1.19x（28 faster / 0 slower） |
| RLC增强 | PPU | `standard_gamma@standard_gamma` | 1.07x-1.19x（15 faster / 0 slower） |
| RLC增强 | PPU | `uniform@uniform` | 1.13x-1.19x（12 faster / 1 slower） |
| RLC增强 | PPU | `nnpack_spatial_convolution@nnpack_spatial_convolution` | 1.06x-1.34x（7 faster / 0 slower） |
| RLC增强 | PPU | `perf_fft@fft` | 1.07x-1.25x（10 faster / 0 slower） |
| RLC增强 | PPU | `log_normal_@log_normal_` | 1.05x-1.15x（15 faster / 0 slower） |
| RLC增强 | PPU | `reflection_pad2d_backward@reflection_pad2d_backward` | 1.06x-1.19x（12 faster / 1 slower） |

注：`addmv`、`weight_int4pack_mm`、`topk_w8a16_fp8` 不在 47 个 key-op 清单内，但属于 BLAS/量化 mm 主流算子，单列；`topk` 在扫描中有 6 行 slower，与正确 record 的结论不一致，只作候选。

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
