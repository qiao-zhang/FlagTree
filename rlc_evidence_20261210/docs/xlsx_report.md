# full_1201 A/B 的 xlsx（用 gated 复测覆盖）

生成方式与 zl_bench 现有报表一致：`rlc_report.py`（openpyxl），输入是
`ab_compare.py --csv` 的逐行统计。

## 文件

| 文件 | 内容 |
| --- | --- |
| `full_1201_ab_gated.xlsx` | full_1201/ab 的 742 op / 25,319 行；其中 8 组算子共 70 行替换为 gated 复测 |
| `full_1201_ab_gated_ops.xlsx` | 只含 8 组被复测算子（70 行），全部是 gated 数据 |

## 覆盖规则

- 基础数据：`runs/ppu/full_1201/ab/rows.csv`（build `65e1fc156`，全部 `replay_fallback`）；
- 替换键：`(op, dtype, size_detail)`，逐行覆盖；
- 替换来源（build `478fde9ad`，6 轮正确 record）：

```text
main:mm@mm                                  20 行
main:bmm@bmm                                10 行
main:perf_sort@sort                          3 行
main:linalg_qr@linalg_qr                     3 行
main:any_dims@any                            1 行
vllm:perf_router_gemm@blas_perf_parallel     10 行
vllm:indexer_k_quant_and_cache...           21 行
vllm:moe_sum@moe_sum                         2 行
```

未替换的行仍是 full_1201 的旧数据；`备注` 列会写明“替换 n/总数 行；其余行仍是
full_1201 (65e1fc156) 数据”。

## 复现命令

```bash
cd /workspace/zl_bench
python3 rlc_report.py \
  --csv /tmp/opencode/full1201_ab_gated.csv \
  --notes /tmp/opencode/gated_notes.csv \
  --key-ops ops/key_ops_ppu.txt \
  --out runs/ppu/full_1201/rlc_regression_evidence/full_1201_ab_gated.xlsx \
  --title "RLC Enhance 开启前后算子性能对比（full_1201 + gated 复测覆盖）" \
  --env "full_1201/ab: 65e1fc156, replay_fallback；8 组/70 行替换为 478fde9ad 复测"
```

## 注意

- `perf_sort` 是 int32，`rlc_report.py` 没有 int32 列，增益只计入
  “最大绝对变化”，备注会标注“int32 3 行未按 dtype 分列”；
- 等 gated 完整 Tier0（47 key ops）结束后，建议把 47 个 key op 的全部行替换为
  Tier0 结果再生成一版，届时 full_1201 的旧 `replay_fallback` 行会进一步减少。
