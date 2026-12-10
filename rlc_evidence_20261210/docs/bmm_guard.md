> **注意（2026-12-10）**：下列 “3 faster” 是在含 `baseline_gate_bug` 的
> build 上测的（A 侧被拖慢），已作废。gated build（`478fde9ad`）复测：
> 5 shape × 2 dtype **全部 same**；guard 的作用是把 P2 的 5/5 slower
> 拉回持平，见文末。

# bmm store-convert guard（已提交）

## 改动

commit：`677e07f6a fix(ppu): keep one-shot coalesced store converts from address-chain duplication`

在 `LayoutRematerialization::backwardRematerialization(ConvertLayoutOp)` 增加：

> 对 blocked→blocked、单次使用/被 one-shot coalesced store 消费的 value convert，
> 不做 backward remat，保留 convert。

理由：bmm 的 backward remat 会把 store 的 ptr/mask/offset 链复制到另一种布局，
删掉 1 个 8KB convert；后续 CSE 合并重复链并选择较差布局，实测 -11%。

## bmm 6 轮结果（正确 record）

| 阶段 | rows | faster | slower | same | 最差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2（guard 前） | 5 | 0 | 5 | 0 | -12.6% |
| guard 后 | 5 | 3 | 1 | 1 | -7.6% |

guard 后逐行：

```text
4x98x1024x4096   +3.03%
4x98x6144x4096   +0.88%
4x98x512x3584    +4.97%
4x98x4608x3584   +0.66%
4x256x512x3584   -7.60%   <- 仍慢
```

### 仍慢的一行

`4x256x512x3584` float32：

- A：store `#blocked2`，1 个 convert；
- B：store `#blocked1`，0 个 convert，地址链复制；
- 在最终 TTGIR 上做 pass 级 ablation 能保留 convert（guard 生效）；
- 但全 pipeline 从 TTIR 重编译仍在更早的 RLC 调用删掉，最终 -7.6%。

已记录为已知限制；继续修需要 stage/global 级约束，而不是单次 pass guard。

## 正向对照（guard 后 6 轮）

| op | 结果 |
| --- | --- |
| perf_sort | +4.84% / +12.85% / +11.89%，faster |
| linalg_qr | +9.70% / +9.83% / +8.84%，faster |
| any_dims | same（-0.01%） |
| perf_router_gemm | 7 faster / 0 slower，最高 +42.7% |
| indexer_k_quant | 21/21 faster，最高 +19.0% |

pass fixtures 8/8；`repro/test_evidence.py` 5/5。

## 结论

- 该 guard 是**净收益**：bmm 4/5 改善，正向收益全部保留。
- 剩余 bmm 1 行 -7.6% 与 conv2d/topk/flash_mla/mm 仍需在 guard build 上
  重跑完整 6 轮 Tier0 后判断。
- 完整 6 轮 Tier0（guard build）已启动，输出 `/tmp/opencode/tier0_guard_full`。

## gated build 复测（`478fde9ad`，6 轮）

```text
4x98x{1024,6144,512,4608}x{4096,3584} + 4x256x512x3584
float32/bfloat16, 10 行: faster 0, slower 0, same 10
```

`4x256x512x3584` 的 -7.6% 也消失（P2 的 -12.6% 回退被 guard 消除）。
之前记录的 “+3.03%/+4.97%” 不再引用。
