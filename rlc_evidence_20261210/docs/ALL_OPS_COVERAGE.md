# 全 op 覆盖扫描（Phase 1）

目标：把离线 IR 检查从十几个 severe 样本扩展到 `ab/r1_a` 的**大多数 op**，
先回答“RLC on/off 到底改不改这个 op 的布局”，再对有变化的 op 加深。

## 方法

- 输入：`runs/ppu/full_1201/ab/r1_a/{main,vllm}/<op>/ttir/<hash>/<kernel>.ttir`
  （742 个 op、20,530 个变体）。
- 每个 op 的每个 **kernel 名**取 1 个代表变体（不是全变体），避免组合爆炸。
- 同一个已安装 build（commit `9b1cb348f`）：
  - `--base-env FLAGTREE_RLC_ENHANCE=0`
  - `--new-env FLAGTREE_RLC_ENHANCE=1`
- `--stage ttgir`，比较 `make_ttgir` 输出。
- 每个 op 结束后只保留 `variants.tsv` / `rows.tsv` / `layout_summary.tsv` /
  `errors.log`，删除 `base/`、`new/` 原始 TTGIR，控制磁盘。
- 结果是可断点续跑的：master 已有 `(repo, op)` 就跳过。

驱动：`repro/scan_all_ops.py`。

```bash
cd runs/ppu/full_1201/rlc_regression_evidence
python3 repro/scan_all_ops.py --timeout 600 --jobs 8
```

## 输出

`verification/offline_ir_gate_scan/all_ops_coverage.tsv`，每行一个 op：

| 列 | 含义 |
| --- | --- |
| `repo/op` | main 或 vllm 下的算子 |
| `kernels` | 该 op 取到的不同 kernel 数 |
| `variants` | 原始 TTIR 变体总数（不代表本次编译数） |
| `changed` | 代表变体里 RLC on/off 有差异的个数 |
| `conv_lt0/eq0/gt0` | convert 减少/不变/增加的代表变体数 |
| `affected_rows` | `rows.tsv` 中受影响的 benchmark 行数 |
| `status` | ok / timeout / fail |

## 怎么读

- `changed=0`：RLC 在该 op 的代表 kernel 上没有布局变化，基本可以排除
  这一轮的共性回退。
- `conv_gt0>0`：需要进入 Phase 2，加深到该 op 的更多变体并做计时。
- `conv_lt0>0`：convert 减少，按性质偏正向，计时确认即可。
- `conv_eq0` 且 `changed>0`：纯布局/order 变化，按性质可能快也可能慢，
  计时优先级低于 `conv_gt0`。

## 重要限制

- **convert 数量 ≠ 性能**；本表只用于筛选和排优先级。
- 每个 kernel 只取 1 个代表变体，是下界；`changed=0` 不代表所有变体都不变。
- `--stage ttgir` 不含 SASS/hgbin；shared/occupancy 未测量。
- timeout 的 op 需要单独缩小范围后重跑。

## Phase 2（按结果推进）

1. 把 `conv_gt0>0` 的 op 加入 `TIMING_PLAN.md`；
2. 对这些 op 跑全变体 `ir_gate`（或按 benchmark 行抽样）；
3. Tier0 结束后做正确 record 计时；
4. 只有实测确认的回退才改代码。

## 最终结果（742/742 完成）

```text
ops            742
status         ok 742（无 timeout/fail）
changed ops    653
conv_lt0 ops   177
conv_gt0 ops    34
affected rows  2658（按行去重前求和）
```

### 34 个正增量 op

```text
+2  slow_conv2d_backward
+2  index_put__acc_true / index_put_impl_acc_true / index_put_acc_true
+2  index_put__acc_false / index_put_impl_acc_false / index_put_acc_false
+1  flash_mla (main/vllm)
+1  perf_fused_recurrent_gated_delta_rule
+1  sparse_semi_structured_addmm
+1  weight_int4pack_mm
+1  qwen4_qsa_mqa_paged_dot_vs_vendor
+1  smm
+1  topk_w8a16_fp8
+1  flash_attn_varlen_opt_func
+1  convolution_overrideable
+1  slow_conv_transpose2d
+1  perf_adaptive_avg_pool2d / _out
+1  masked_scatter_backward
+1  slow_conv_dilated2d / _out
+1  combinations
+1  cudnn_convolution
+1  masked_select
+1  coalesce
+1  nonzero_numpy
+1  thnn_conv2d
+1  topk
+1  convolution
+1  linalg_lstsq
+1  convolution_backward / _out
```

前 14 个已在 `TIMING_PLAN.md` 按 convert 张量尺寸分类；其余 20 个属于
Phase 2，需要同样的“小索引 vs 大张量”判定后再排计时优先级。

### 覆盖结论

- **653/742 个 op 在 RLC on/off 下有布局变化**：RLC 的影响面很广，不能只
  看几个 severe 样本。
- **177 个 op 的 convert 减少**，34 个增加；大多数变化是 order/layout。
- 由于 Phase 1 每个 kernel 只取 1 个代表变体，以上是**下界**；`changed=0`
  不代表所有变体都不变。
- 34 个正增量里，已确认 14 个多为小索引 convert；剩余 20 个需要 Phase 2。
