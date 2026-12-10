# 继续工作所需的上下文（RESUME）

## 目标

在 PPU 平台上修复 RLC 增强（`FLAGTREE_RLC_ENHANCE=1`）的共性回退，
同时不破坏 Tier0/Tier1 关键算子；RLC 保持**默认关闭**，直到完整验证通过。

## 已完成

### 代码

- 仓库：`https://github.com/qiao-zhang/FlagTree.git`
- 分支：`rlc_enhance_ppu_v2`
- 提交：`677e07f6a`
- 文件：`third_party/ppu/spec_cpp/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp`
- 补丁：证据包内 `implementation/P0_P2.patch`

包含：

- P0：scatter/decoalesce/load guard 无条件化、128-bit 早退修正、AxisInfo
  构建条件、store/dup-load 解耦、atomic 并行度 guard；
- P1：reduce 轴线程化（`threadsPerWarp[axis] >= 16`），修复 sort hist；
- P2：duplicable-load remat 限定到 MMA 函数，修复 any_dims。

### store-convert guards（最新提交 `478fde9ad`）

- bmm guard `677e07f6a`；mm guard `bd1fd75bb`
  （`commitIfProfitable` 的 `proposalHitsOneShotMatmulStore`）。
- **`478fde9ad` 修复严重 bug**：bmm guard 未按 `enable-rlc-enhance` 生效，
  连 RLC-off 基线也改了，导致 `moe_sum 10000x1x65536` A 61.7ms vs 1.25ms。
  现在 guard 只在 `enableStoreLayoutRemat || enableDuplicableLoadRemat` 时生效。
- gated 复测（6 轮，A 已恢复）：
  - mm 慢行 20 行 **全部 same**（此前 14 faster 是 A 污染，作废）；
  - bmm 5 shape×2 dtype **全部 same**（P2 的 5/5 slower 被消除）；
  - sort +4.03%~+11.84%、QR +8.32%~+9.45%、any_dims same；
  - router_gemm 7 faster/0 slower（最高 +42.7%）；
  - indexer 11 faster/9 same，最高 +6.0%（此前 21/21、+19.1% 作废）。
- 证据：`docs/baseline_gate_bug.md`、`docs/optimization_summary_table.md`。

gated build 的完整 6 轮 Tier0 正在运行：`/tmp/opencode/tier0_gated`
（47 ops、282 items），watcher `finish_tier0_gated.sh` 会自动出
`verification/tier0_gated.md` 并推送备份分支。
结果未出前 **不要重装/覆盖当前 `triton`**（安装 = gated build，
`libtriton.so` sha256 `f8832b87...9b3f`）。

### 真实复跑（正确 record，1 轮，undecided）

| 算子 | 修复前 | 修复后 |
| --- | ---: | ---: |
| `perf_sort` 64/256/1024 | ~-96.6% | +4.06% / +11.81% / +11.83% |
| `linalg_qr` reduced/complete/r | ~-50% | +9.48% / +9.42% / +8.07% |
| `any_dims` [100,256,100] | -68.6% | **+0.05%** |

pass fixtures 8/8，`repro/test_evidence.py` 5/5，PPU build EXIT:0。

### 离线全 op 扫描

- 742 个 op（main 680 + vllm 62），每个 kernel 取 1 个代表变体；
- 653 个 op 有布局变化，177 个 convert 减少，34 个 convert 增加；
- 结果：`verification/offline_ir_gate_scan/all_ops_coverage.tsv`；
- 34 个正增量中，14 个已按张量尺寸分类：
  - 小索引 convert（低风险）：flash_mla、flash_attn_varlen、
    convolution_overrideable、adaptive_pool、slow_conv2d_backward、
    topk_w8a16、smm、qwen4；
  - 含大/中张量（重点计时）：sparse_semi_structured_addmm、
    weight_int4pack_mm、slow_conv_transpose2d、
    perf_fused_recurrent_gated_delta_rule。

## 未完成

- 最终完整 6 轮 Tier0（bmm+mm 合并 build）在 `/tmp/opencode/tier0_final`
  运行；结束后看 `verification/tier0_final.md`。未完成前**不要重新安装/
  覆盖当前 `triton` 包**，否则 A/B 会变成混合二进制，验收作废。
- 已知剩余限制：conv2d/topk/flash_mla 的小幅布局回退、bmm 1 行 -7.6%，
  见 `docs/remaining_limitations.md`（判定为接受限制，不再修）。

## 下一步（按优先级）

1. 等最终 Tier0 结束，读 `verification/tier0_final.md`：
   - 若 slower 只剩 conv2d/topk/flash_mla/bmm 已知项 → 结论“停止”并
     保持 RLC 默认关闭；
   - 若出现新的 slower → 按 `docs/TIMING_PLAN.md` 定位后再决定。
2. 计时 P0：`convolution_backward` 的 12 个正增量（20 个 float64 行）；
3. 计时 P1：`nonzero_numpy`、`sparse_semi_structured_mm`、`flash_mla`；
4. 计时 P2：`argsort`、`linalg_qr_out`、`lu_solve`、`linalg_lu_solve`；
5. 只有实测确认的回退才改代码；convert 数量只用于筛选，不是性能结论。

## 关键约束

- **convert_layout 数量 ≠ 性能**：变少可能更慢，变多可能更快；必须实测。
- RLC 默认关闭；`FLAGTREE_BACKEND=ppu` 才能构建 PPU 包。
- 当前环境有两个 GitHub PAT 曾出现在对话里，已从 session 导出中脱敏；
  请在新机器上**撤销/轮换**。

## 另一台机器如何继续

```bash
git clone https://github.com/qiao-zhang/FlagTree.git
cd FlagTree
git fetch origin rlc_enhance_ppu_v2 rlc_evidence_20261210
git worktree add /tmp/rlc_code origin/rlc_enhance_ppu_v2
git worktree add /tmp/rlc_backup origin/rlc_evidence_20261210
```

然后阅读：

```text
/tmp/rlc_backup/rlc_evidence_20261210/BACKUP_README.md
/tmp/rlc_backup/rlc_evidence_20261210/docs/TIMING_PLAN.md
/tmp/rlc_backup/rlc_evidence_20261210/docs/ALL_OPS_COVERAGE.md
/tmp/rlc_backup/rlc_evidence_20261210/session/transcript.md   # 本 session 的可读记录
```

`session/transcript.md` 是脱敏后的可读 transcript；原始 JSONL
（`session.jsonl`，含 reasoning/tool 输出）未推送到公开仓库，
只保留在本机备份包内。如确需导入另一台 OpenCode，请先确认目标 DB schema
一致，并自行迁移，不要直接覆盖 `opencode.db`。
