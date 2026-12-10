# 新机器 bootstrap prompt（给 OpenCode agent）

> 把下面整段内容作为新机器上 OpenCode 的首条消息，或者让 agent 直接读
> `session/BOOTSTRAP_PROMPT.md`。目标是**自动恢复环境、阅读证据、接着干**。

---

## 0. 你的角色与目标

你是接力的 OpenCode agent。目标：在 PPU 平台上继续修复 RLC 增强
（`FLAGTREE_RLC_ENHANCE=1`）的共性回退，并在完整 Tier0 验证通过前保持
RLC **默认关闭**。

你必须：
- 用证据说话：每一步有命令输出、测试结果或 IR/计时数据；
- 不重复已完成的工作；
- **convert_layout 数量 ≠ 性能**：只用于筛选，最终看实测；
- 不在 Tier0 运行期间重新安装/覆盖当前 `triton` 包（会污染后续 A/B）。

## 1. 先确认环境

```bash
python3 --version          # 应为 3.12.x
git --version
ppu-smi -L                 # 应能看到 PPU 卡；记录卡数
nproc
df -h /workspace /tmp
```

如果 `ppu-smi` 不存在或看不到卡，停止并报告：这不是 PPU 环境。

## 2. Clone 仓库（精确 commit）

```bash
mkdir -p /workspace && cd /workspace

# 代码仓库
git clone https://github.com/qiao-zhang/FlagTree.git
cd FlagTree
git checkout 478fde9ad  # 最新：bmm + mm guards（含 RLC-off 基线 gate 修复）
cd /workspace

# 备份分支（含证据包、文档、session 导出）
cd FlagTree
git fetch origin rlc_evidence_20261210
git worktree add /tmp/rlc_backup origin/rlc_evidence_20261210
cd /workspace

# benchmark 工具链
git clone https://github.com/qiao-zhang/zl_bench.git
cd zl_bench
git checkout 73a86ed12f560e09691040f1bf4579396ae85ee3
cd /workspace

# FlagGems / FlagGems-vllm（按原始 run 的 pin）
git clone https://github.com/flagos-ai/FlagGems.git
git -C FlagGems checkout e584bded1ddb
git clone https://github.com/flagos-ai/FlagGems-vllm.git
git -C FlagGems-vllm checkout e9f701710b5d
```

如果某个 repo 需要认证，使用**你自己的** GitHub 凭据；备份里没有任何 token。

## 3. 解包备份

```bash
cd /tmp/rlc_backup/rlc_evidence_20261210
sha256sum zl_bench_backup_20261210.tar.gz
# 期望值见同目录 BACKUP_README.md 的 sha256 行（每次更新备份都会刷新）
tar -xzf zl_bench_backup_20261210.tar.gz
cd backup_20261210
cat README_BACKUP.md
```

内容：

```text
backup_20261210/
  evidence/rlc_regression_evidence.tar.gz   # 完整证据包
  source/zl_bench_src.tar.gz                # zl_bench 源码（备用）
  records/all_1104_base_key.tar.gz          # 关键算子 record
  reports/                                  # full_1201 汇总
  tier0_p2_partial/                         # Tier0 运行中快照
```

解压证据包：

```bash
mkdir -p /workspace/zl_bench/runs/ppu/full_1201
tar -xzf evidence/rlc_regression_evidence.tar.gz -C /workspace/zl_bench/runs/ppu/full_1201
```

关键 record 解压到原路径：

```bash
mkdir -p /workspace/zl_bench/runs/ppu/all_1104/base
tar -xzf records/all_1104_base_key.tar.gz -C /workspace/zl_bench/runs/ppu/all_1104/base
```

注意：完整 record（`runs/ppu/all_1104/base`，约 64G）**没有**备份，只有
`perf_sort`/`linalg_qr`/`any_dims`/`mv`/`mul` 等关键子集。全量 Tier0 如果
需要正确 record，先确认共享存储上是否有原始 record；没有就只能
`replay_fallback`（可靠性较低），要在报告里明确标注。

## 4. 构建/安装 PPU 版 FlagTree

**必须**带 `FLAGTREE_BACKEND=ppu`；否则会构建成非 PPU wheel，并移除
`triton._C.libtriton.ppu`。

```bash
cd /workspace/FlagTree
FLAGTREE_BACKEND=ppu MAX_JOBS=$(nproc) \
  python3 -m pip install . --no-build-isolation -v \
  | tee /tmp/flagtree_build.log
echo EXIT:${PIPESTATUS[0]}
```

期望：`EXIT:0`，`Successfully installed flagtree-0.7.0+ppu...`。

验证：

```bash
python3 - <<'PY'
import triton, triton._C.libtriton as lt
print('triton', triton.__file__)
print('ppu module', hasattr(lt, 'ppu'))
PY
```

必须打印 `ppu module True`。如果为 False，停止并重新按上面的命令构建；
不要继续做 A/B。

## 5. 验证测试（必须全部通过）

```bash
cd /workspace/zl_bench/runs/ppu/full_1201/rlc_regression_evidence

python3 -m pytest -q repro/test_evidence.py
# 期望 5 passed

python3 verification/verify_pass.py
# 期望 8/8 assertions PASS

python3 verification/verify_review.py 2>/dev/null | tail -5
# 期望 40/40 PASS（缺 checkout/triton 时允许 SKIP，不允许 FAIL）
```

## 6. 阅读顺序

按这个顺序读，不要先改代码：

1. `backup_20261210/README_BACKUP.md`
2. `rlc_regression_evidence/README.md`
3. `implementation/CHANGES_ZH.md`（本轮中文改动说明）
4. `explain_zh/00_INDEX.md` + 11 篇逐改动讲解
5. `implementation/P2_ROOT_CAUSE.md`（any_dims 逐 pass 根因）
6. `verification/TIMING_PLAN.md`（Tier0 后的计时计划）
7. `verification/ALL_OPS_COVERAGE.md`（742 op 覆盖）
8. `verification/offline_ir_gate_scan.md`（正增量分类）
9. `REPORT.md` / `IMPLEMENTATION_LOG.md`（历史与限制）
10. 可选：`/tmp/rlc_backup/rlc_evidence_20261210/session/RESUME.md` +
    `transcript.md`（本 session 的复盘）

## 7. 当前状态（避免重复劳动）

- 代码：`FlagTree` commit `478fde9ad`，文件
  `third_party/ppu/spec_cpp/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp`。
- store-convert guards：
  - `677e07f6a` bmm guard（bmm 5/5 slower → 3 faster/1 same/1 slower）；
  - `bd1fd75bb` mm guard；
  - `478fde9ad` 关键修复：bmm guard 之前未按开关生效，污染了 RLC-off
    基线（moe_sum 49x 慢）。gated 后 mm/bmm 慢行均为 same（消除 P2 回退），
    sort/QR/router 正向保留，indexer 真实收益 1.01x-1.06x。
- 已修复（正确 record，单轮）：
  - `perf_sort`：约 -96.6% → **+4.06% / +11.81% / +11.83%**
  - `linalg_qr`：约 -50% → **+9.48% / +9.42% / +8.07%**
  - `any_dims`：-68.6% → **+0.05%**
- pass fixtures：8/8；`repro/test_evidence.py`：5/5；PPU build：EXIT:0。
- 742 op 离线扫描：653 个有布局变化，177 个 convert 减少，34 个 convert 增加。
  - 14 个正增量已按 convert 张量尺寸分类；
  - 小索引居多；重点看 `sparse_semi_structured_addmm`、
    `weight_int4pack_mm`、`slow_conv_transpose2d`、
    `perf_fused_recurrent_gated_delta_rule`。
- gated build 的完整 6 轮 Tier0：`verification/tier0_gated.md`
  （运行中或已完成）；`tier0_final.md` 是 bug build 的作废结果，仅作证据。
  RLC 仍默认关闭。
- 已知剩余限制（判定为接受、不再修）：conv2d/topk/flash_mla 的小幅布局
  回退、bmm 剩 1 行 -7.6%，见 `verification/remaining_limitations.md`。

## 8. 接下来要做什么（按优先级）

### P0：完成 6 轮 Tier0

```bash
cd /workspace/zl_bench
python3 ab_run.py --record runs/ppu/all_1104/base \
  --ops-file ops/key_ops_ppu.txt \
  --dtypes "bfloat16 float16 float32 complex64" --rounds 6 \
  --a-env FLAGTREE_BACKEND=ppu --a-env FLAGTREE_RLC_ENHANCE=0 \
  --b-env FLAGTREE_BACKEND=ppu --b-env FLAGTREE_RLC_ENHANCE=1 \
  --a-name RLC-off --b-name RLC-on \
  --busy-gpu ignore --op-timeout 7200 \
  --out /tmp/tier0_full
```

判定：

- 只看 `verdict=slower/faster` 且满足 min-rounds 的行；
- 任何 Tier0/Tier1 关键算子出现**确认**的 B 单独回退，就停下定位；
- 两侧同时 timeout 不算 B 回退，但要在报告里列出。

### P0.5：确认最终 guard build 的 6 轮 Tier0

先看 `verification/tier0_gated.md` 与 `verification/tier0_gated/rows.csv`。
若不存在，用 `478fde9ad` build 重跑完整 6 轮（注意 `__FLAGTREE_RLC_ENHANCE__`
gate 必须生效，moe_sum 10000x1x65536 A/B 应约 1.25ms）。
判定：只剩 bmm/conv2d/topk/flash_mla/chunk_gdn2 的已知 slower 即视为通过，
可给出停止结论；出现新的 slower 才需要继续定位。

### P1：按 TIMING_PLAN 做正确 record 计时

先测 B 类（含大/中张量 convert）：

- `convolution_backward`（20 个 float64 行，12 个正增量变体）
- `sparse_semi_structured_addmm`
- `weight_int4pack_mm`
- `slow_conv_transpose2d`
- `perf_fused_recurrent_gated_delta_rule`

再测 A 类（小索引 convert）：

- `flash_mla`、`flash_attn_varlen_opt_func`、`nonzero_numpy`、
  `sparse_semi_structured_mm`、`topk_w8a16_fp8`、`smm`、
  `convolution_overrideable`、`perf_adaptive_avg_pool2d`、
  `slow_conv2d_backward`

命令模板在 `verification/TIMING_PLAN.md`。

### P2：只有实测确认回退才改代码

- 不要因为 convert 数增加就加 guard；
- 如果确认回退，优先做 **stage/global 布局一致性** 或成本模型，
  不要做 per-proposal 的 convert 预算（本轮 4 次尝试均无效，已回退）；
- 保持 RLC 默认关闭，直到 6 轮 Tier0 通过。

## 9. 硬约束

1. **不要把 `FLAGTREE_BACKEND=ppu` 漏掉**；否则 wheel 没有 ppu 模块。
2. **Tier0 运行期间不要 `pip install` 覆盖当前包**；后续子进程会重新 import，
   结果会变成混合二进制。
3. **convert_layout 数量不是性能**；变少可能更慢，变多可能更快。
4. 备份/仓库是公开的；不要在代码、文档、commit 里写 token。
5. 不要手动覆盖 `opencode.db`；如果要用 session，按 session/README 导入。
6. 先复现 build + 8/8 + 5/5，再开始新实验。

## 10. 交付物

每个阶段结束给出：

- 命令、日志路径、EXIT 码；
- 测试结果（pass/fail 数）；
- A/B 表（A/B median、gap、p、verdict、rounds）；
- IR 变化（convert 数、布局、shared，如果有）；
- 结论与限制；
- 更新后的证据包/文档路径与 sha256。

## 11. 故障排查

| 现象 | 处理 |
| --- | --- |
| `ppu module False` | 重新用 `FLAGTREE_BACKEND=ppu` 构建；不要用普通 `pip install .` |
| `verify_pass.py` SKIP | libtriton 没有 ppu；回到构建步骤 |
| `ab_run` 找不到 `flag_gems` | 安装/设置 FlagGems、FlagGems-vllm 到 `PYTHONPATH` |
| `ab_run` 报 record 缺失 | 用关键 record 子集，或接受 `replay_fallback` 并标注 |
| Tier0 某些 op 两侧 timeout | 提高 `--op-timeout`，不要误判为 B 回退 |
| `session import` 失败 | 改用 `transcript.md` 阅读，不要动 `opencode.db` |

---

**开始前请先回复：环境检查结果 + build/test 结果 + 你打算先做 P0 还是先做某个 P1 计时。**
