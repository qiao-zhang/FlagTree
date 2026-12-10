# 本轮 RLC 改动讲解文档（索引）

本目录按“每个改动点一篇”组织，统一结构：

1. **现象**：性能数据、IR 变化、日志
2. **分析**：原因、对应源码
3. **验证**：用什么命令/实验确认
4. **改动**：最终代码做了什么
5. **结果**：修复后的数据/IR

> 重要限制：下文所有真实复跑都是**正确 record、单轮**，`verdict=undecided`
> （`ab_compare` 默认要 ≥6 轮）。单轮数据用于判断方向和量级，不作为最终统计结论。
> 完整 6 轮 Tier0 仍在后台运行。

## 文档列表

| # | 改动点 | 一句话结论 | 主要证据 |
| --- | --- | --- | --- |
| 01 | P0-1 scatter/decoalesce guard 无条件化 | 不再让“删了很多 convert”的 proposal 绕过访存安全 | `verification/single_op_replay_after_p0.md`、`ir/sort_sweep.*` |
| 02 | P0-1b commit 层 load guard | 合并后的小分量 proposal 也不能把 load 改宽/改序 | `implementation/P0_P2.patch`、`pass_results_after_p0.txt` |
| 03 | P0-3 `widensPastVectorAccess` 先查 AxisInfo | 32-bit、宽度 1 的 scatter 不再被 128-bit 早退放行 | patch、sort sweep IR |
| 04 | P0-4 AxisInfo 构建条件 | 只开 access-safety 时也能拿到真实 contiguity | patch、源码条件 |
| 05 | P0-5 store/dup-load 解耦 | 消融标签不再把 dup-load 混进 store-remat | `repro/ablation_results.md` |
| 06 | P0 atomic 并行度 guard | 拒绝把 atomic 目标 retag 到线程并行度更低的结构 | patch、sort pass |
| 07 | P1 reduce 轴线程化 | sort `compute_global_hist_kernel` 不再单 lane 串行 1024 宽归约 | `single_op_replay_p2.md`、sort TTGIR |
| 08 | P2 duplicable-load remat 限定 MMA | any_dims 不再被复制地址链、再被 TLE 翻转 | `P2_ROOT_CAUSE.md`、any_dims TTGIR |
| 09 | 被证伪并移除的尝试 | 4 个 no-op guard 已删除，避免死代码 | `P2_ROOT_CAUSE.md` |
| 10 | 进一步优化空间 | sort/QR/any_dims 与 RLC 架构层面的后续方向 | 本文档 + 现有数据 |

## 最终结果速览（正确 record，单轮）

| 算子 | 修复前 | 修复后 |
| --- | ---: | ---: |
| `perf_sort` 64 / 256 / 1024 | ~-96.6% | +4.06% / +11.81% / +11.83% |
| `linalg_qr` reduced / complete / r | ~-50% | +9.48% / +9.42% / +8.07% |
| `any_dims` [100,256,100] | -68.6% | **+0.05%** |

## 代码与提交

```text
repo:   https://github.com/qiao-zhang/FlagTree.git
branch: rlc_enhance_ppu_v2
commit: 9b1cb348f78e1ffceda5f70f06e40930efec24c8
file:   third_party/ppu/spec_cpp/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
patch:  implementation/P0_P2.patch
```
