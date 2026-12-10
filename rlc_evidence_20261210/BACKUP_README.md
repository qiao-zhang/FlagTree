# RLC 证据与 2026-12-10 备份

本分支只存放备份，不参与构建。代码改动在 `rlc_enhance_ppu_v2`
（commit `9b1cb348f`）。

## 文件

- `zl_bench_backup_20261210.tar.gz`（约 9.4 MB）
  - `backup_20261210/evidence/rlc_regression_evidence.tar.gz`
    完整证据包：REPORT、EVIDENCE_AUDIT、IMPLEMENTATION_LOG、
    P0_P2.patch、P2 根因、逐改动讲解 `explain_zh/`、复跑 CSV/TTGIR。
  - `backup_20261210/source/zl_bench_src.tar.gz`
    zl_bench 工具链源码（排除 160G 的 runs/）。
  - `backup_20261210/records/all_1104_base_key.tar.gz`
    关键算子正确 record：perf_sort / linalg_qr / any_dims / mv / mul。
  - `backup_20261210/reports/`
    full_1201 回退汇总。
  - `backup_20261210/tier0_p2_partial/`
    6 轮 Tier0 运行中的快照（未完成）。
- `session/`
  脱敏后的本 session 导出（transcript + JSONL + RESUME），用于另一台机器继续。
- `docs/`
  11 篇逐改动讲解（现象/分析/验证/改动/结果 + 进一步优化空间），
  与证据包内 `explain_zh/` 相同。

校验：

```text
sha256(zl_bench_backup_20261210.tar.gz) =
e2b75e4be3e32acc31c2cb72802c6e78c9cef6c33c304782e3187fc5b26b166b
```

## 使用

```bash
tar -xzf zl_bench_backup_20261210.tar.gz
cd backup_20261210
cat README_BACKUP.md
```

关键复跑 record 解压到原路径：

```bash
mkdir -p /workspace/zl_bench/runs/ppu/all_1104/base
cd /workspace/zl_bench/runs/ppu/all_1104/base
tar -xzf /path/to/backup_20261210/records/all_1104_base_key.tar.gz
```

证据包：

```bash
tar -xzf backup_20261210/evidence/rlc_regression_evidence.tar.gz
cd rlc_regression_evidence
cat README.md
cat explain_zh/00_INDEX.md
```

## 未包含

- `/workspace/zl_bench/runs`（160G 原始 IR）和 `/workspace/FlagTree`
  构建产物；源码在 GitHub，结论与关键样本在证据包内。
- 任何 token/凭据。
