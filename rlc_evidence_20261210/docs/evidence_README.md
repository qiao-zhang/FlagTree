# RLC Enhance A/B 回退证据包

先读 `READING_GUIDE.md`（给下一个 agent 的阅读顺序/验收 prompt），再读 `REPORT.md`。
本目录是自包含的小包，不依赖原始 `runs/ppu/full_1201/ab`。

快速入口：

- 结论与证据：`REPORT.md`
- 证据充分性自审（能证明什么/不能证明什么）：`EVIDENCE_AUDIT.md`
- 版本与 dirty 清单：`meta/VERSIONS.md`（机器可读：`meta/versions.json`）
- 各仓库 dirty patch：`meta/FlagTree.patch`、`meta/zl_bench.patch`
- commit 级变更审查（3e4e3e1..HEAD）：`COMMIT_REVIEW.md`
- 对独立评审意见的逐条复核：`REVIEW_RESPONSE.md`、`REVIEW_RESPONSE_V2.md`
- 详细开发计划（含代码改动/灰度/验收）：`DEVELOPMENT_PLAN.md`
- 608 行严重回退：`data/severe_regressions.csv`，快速排序表 `data/severe_top_table.md`
- 全量结果（可复算）：`data/rows.csv.gz`
- 原始错误 record / 正确 record：`data/ab_invalid_record.md`、`data/ab_expected.json`
- accuracy gate 已存在的失败/超时：`data/accuracy_skipped.md`
- 全部 severe op 的代表 IR：`ir/severe_reps/`、`ir/severe_reps_manifest.csv`
- 全部变体 IR 指标：`ir/all_variant_metrics.csv.gz`
- 可直接跑的复跑/消融脚本：`repro/`
- 无 GPU 的 pass 级测试与结果：`repro/test_evidence.py`、`repro/test_results.txt`、`repro/ablation_results.md`
- 源码静态审计：`repro/static_audit.py`、`repro/static_audit_results.txt`
- small-component off/on 的 TTGIR 结果：`repro/results/`
- 对评审意见的实机/数据验证：`verification/verify_review.py`、`verification/verify_pass.py`、`verification/*_results.txt`
- shell history 推断 run 命令：`meta/HISTORY_INFERENCE.md`、`meta/history/bash_history_ab_runs.txt`
- 正确 record 下的单 op 实时复跑：`verification/single_op_replay.md`（修复前）与 `verification/single_op_replay_after_p0/`（修复后）
- P0 实际代码/构建/验证：`IMPLEMENTATION_LOG.md`、`implementation/`（`P0.patch`、`build_ppu*.log`）
- P1 代码/构建/真实复跑：`implementation/P0_P1.patch`、`implementation/build_p1.log`、`verification/single_op_replay_p1.md`
- 最终真实收益：sort +4.1%~+11.8%、QR +8.1%~+9.5%、**any_dims +0.05%（修复前 -68.6%）**
- Tier0 冒烟：`verification/tier0_p1.md`（无确认的 key-op 回退；完整 6 轮仍需跑）
- P2 尝试与最终根因：`implementation/P2_attempt.md`、`implementation/P2_ROOT_CAUSE.md`
- 本轮改动中文说明：`implementation/CHANGES_ZH.md`
- 逐改动点讲解（现象/分析/验证/改动/结果 + 进一步空间）：`explain_zh/00_INDEX.md`
- 最终复跑：`verification/single_op_replay_p2.md`、`verification/single_op_replay_p2/`
- **P2 完整 6 轮 Tier0（无 guard）：`verification/tier0_full.md`**
  （2164 行：95 faster / 44 slower / 2003 same；确认回退 bmm/conv2d/topk/flash_mla/mm）
- 6 轮补测 sort/QR/any_dims：`verification/tier0_6r.md`
- 6 轮确认回退的定位：`verification/tier0_regressions.md`（bmm/conv2d/topk/flash_mla/mm）
- 剩余限制与停止理由：`verification/remaining_limitations.md`
- **严重 bug：bmm guard 污染 RLC-off 基线**：`verification/baseline_gate_bug.md`
  （moe_sum 49x 慢；commit 478fde9ad 修复）
- bmm store-convert guard：`verification/bmm_guard.md`（gated 后 10 行 same，消除 P2 5/5 slower）
- mm store-convert guard：`verification/mm_guard_result.md`（gated 后 20 行 same，消除 P2 27 行 slower）
- **gated build 6 轮 Tier0：`verification/tier0_gated.md`**、`verification/tier0_gated/`
- bug build 的作废 Tier0：`verification/tier0_final.md`（仅作证据）
- 最终 build 离线重编译全部 IR fixture：`verification/offline_recompile_final.md`
- 全变体 RLC on/off IR 扫描：`verification/offline_ir_gate_scan.md`（conv 12 个正增量变体）
- Tier0 后的计时计划：`verification/TIMING_PLAN.md`、`verification/offline_ir_gate_scan/all_ops_timing_candidates.tsv`
- 最终代码/构建：`implementation/P0_P2.patch`、`implementation/build_final.log`
- 全轮次状态：`data/ops_status_all_rounds.csv`、`data/run_inventory.csv`
- 文件完整性清单：`meta/MANIFEST.sha256`、`meta/manifest.json`
- 无 GPU 的 pass 级测试结果：`repro/test_results.txt`、`repro/static_audit_results.txt`
- 13 个代表样本的 A/B 数据：`data/selected_rows.csv`
- 逐轮稳定性：`data/round_timings.csv`
- IR 原文与 diff：`ir/`
- 关键 RLC 源码摘录：`source/`
- run.log 与 record 缺失证据：`logs/`
- 复跑/核对命令：`meta/commands.md`

核心结论：

1. 本轮 `record` 路径少了一层（`all_1104` vs `all_1104/base`），743/743 个 op 都是 `replay_fallback`，A/B 不是严格的同 config 对比。
2. 最严重回退是 sort/set 类：RLC 删掉了 scatter store 前的 `sizePerThread=1` 写回布局转换，`shared` 从 8192 降到 64，但写回失去合并访存，`sort [4096,4096]` 从 9.16ms 变成 408.8ms。
3. 第二类是 RLC 插入/重排 `convert_layout` 走 shared memory：`linalg_qr` shared 512→2048（约 2x），`upsample` gather shared 32→4096、conv 1→13（最差 -99.8%），`convolution_backward` conv 1→5，`any_dims` shared 1024→8192。
4. `gate=unchanged` 不能用于否定 fallback 行：36 行 upsample 严重回退被 gate 标成 unchanged，但实际 A/B kernel hash 和 TTGIR 都不同。
