# OpenCode session export (sanitized)

本目录是 `ses_da260ec04ffelWZF5PK2xvvorw` 的脱敏导出，用于在另一台机器上
继续工作。

## 文件

- `transcript.md`：可读 transcript（user/assistant 文本 + tool 输入/输出，
  tool 输出截断到 1800 字符；reasoning 不导出）。
- `session.jsonl.gz`：完整 session 行（session/message/part，含 reasoning），
  已脱敏，gzip 压缩。
- `RESUME.md`：当前目标、已完成、未完成、下一步、关键约束。
- `BOOTSTRAP_PROMPT.md`：给新机器 agent 的自包含启动 prompt（推荐作为首条消息）。
- `MANIFEST.sha256`：本目录文件校验。

## 脱敏

写入前对所有字符串做了替换：

- `github_pat_[A-Za-z0-9_]+` → `<REDACTED_PAT>`（55 处）
- `GIT_PUSH_TOKEN='...'` → `<REDACTED>`（43 处）
- `Authorization: ...` → `<REDACTED>`（25 处）
- `Bearer ...` → `Bearer <REDACTED>`（3 处）

导出的表只有 `session_v2` / `session_message` / `session_part`；
**没有** `credential` 表，也没有原始 `opencode.db`。

注意：`qiao-zhang/FlagTree` 是**公开仓库**；本目录会随备份分支公开。
请勿在此放任何 token/密钥；曾出现在对话里的 PAT 请立即撤销/轮换。

## 怎么用

1. 先读 `RESUME.md` 和 `transcript.md`；
2. 代码在 FlagTree `rlc_enhance_ppu_v2`（commit `9b1cb348f`）；
3. 计时计划在 `../docs/TIMING_PLAN.md`；
4. `session.jsonl.gz` 仅用于需要逐条回放时；OpenCode 的 DB schema 可能随版本
   变化，不建议直接覆盖 `opencode.db`，更不要导入未经校验的原始行。

## 快照

导出时间：2026-12-10 17:03（本地）。之后新增的对话不在本快照内。

## 原生导入（推荐）

已验证（隔离的 `XDG_DATA_HOME`）：

```bash
gunzip -c session_native.json.gz > /tmp/session_native.json
opencode session import /tmp/session_native.json --directory /path/to/workspace
opencode --session ses_da260ec04ffelWZF5PK2xvvorw
```

说明：

- `session_native.json.gz` 是 OpenCode 原生 `session export` 格式，含
  `info` + `messages`；已按 token 正则脱敏（35 处 `github_pat_*`）。
- 导入会在目标机器创建/覆盖同 ID 的 session；新机器上没有冲突。
- 如果只想阅读而不是恢复，直接用 `transcript.md` 即可，不需要导入。
- `--directory` 建议指向新机器上的工作目录（例如
  `/workspace/zl_bench`），否则文件路径仍指向旧机器。
