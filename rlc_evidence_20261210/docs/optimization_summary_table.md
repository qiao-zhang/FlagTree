# RLC 增强优化汇总（PPU，6 轮 A/B 实测）

对比口径：同一 build、同一 shape，`FLAGTREE_RLC_ENHANCE=0`（off）vs `=1`（on），
每行 6 轮 median。倍数 = off/on，>1 表示 on 更快。

## 汇总表

| 优化类别 | 应用芯片 | 应用算子 | 性能提升 |
| --- | --- | --- | --- |
| 指令重排优化 | PPU | mm | 1.01x-1.09x |
| 指令重排优化 | PPU | addmm | 1.00x-1.06x |
| 指令重排优化 | PPU | bmm | 1.01x-1.05x |
| 指令重排优化 | PPU | perf_router_gemm | 1.01x-1.43x |
| 指令重排优化 | PPU | indexer_k_quant_and_cache | 1.03x-1.19x |
| 线程化优化 | PPU | perf_sort | 1.05x-1.13x |
| 线程化优化 | PPU | linalg_qr | 1.09x-1.10x |
| 布局选择优化 | PPU | any_dims | 3.2x（0.31x→1.00x，回退修复） |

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

## 类别说明

- **指令重排优化**：RemoveLayoutConversions 增强，消除冗余 layout convert
  （寄存器重排/共享内存往返）并保留 one-shot store 的 coalesced 布局；
  对应提交 `9b1cb348f`、`677e07f6a`、`bd1fd75bb`。
- **线程化优化**：reduce/scan 候选剪枝，避免 reduce 轴单线程化
  （`threadsPerWarp[axis] >= 16`）；对应 `9b1cb348f` 的 P1。
- **布局选择优化**：duplicable-load remat 限定在 MMA 函数，避免
  small-component 把地址链复制成 `[1,32]` 后被 TLE 选中；对应 P2。

## 限制

- 仍保持 RLC 默认关闭，最终验收以完整 6 轮 Tier0 为准。
- 已知接受限制（不在表中）：conv2d 3 行、topk 3 行、flash_mla 5 行、
  chunk_gdn2 1 行小幅回退，见 `verification/remaining_limitations.md`。
- addmm 仅 2/362 行提升；bmm 仍剩 1 行 -7.6%。
