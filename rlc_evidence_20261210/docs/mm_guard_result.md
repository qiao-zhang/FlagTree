> **注意（2026-12-10）**：下列 “faster 14/0” 是在含 `baseline_gate_bug`
> 的 build 上测的，A 侧被拖慢，收益虚高。gated build（`478fde9ad`）复测见文末：
> **20 行全部 same**；guard 的真实作用是“消除 P2 的 slower”，不是加速。

# mm small-component store guard（已提交）

commit：`bd1fd75bb fix(ppu): keep one-shot matmul store converts in small-component solving`

在 `commitIfProfitable` 增加 `proposalHitsOneShotMatmulStore`：对 one-shot、
warp-coalesced、producer cone 到达 `tt.dot` 的 store，如果 proposal 改它的
value/ptr encoding，就拒绝，保留 blocked→blocked convert。避免
small-component 复制 store 地址链、CSE 合并成差布局。

## mm 6 轮（慢行 shapes）

```text
rows 20: faster 14, slower 0, same 2, undecided 4
fastest +8.8%
```

候选还通过了全 pipeline IR 验证：`mm 16x1024...` candidate conv=1（P2 B=0）。

## 正向对照（同一 build，6 轮）

| op | 结果 |
| --- | --- |
| perf_sort | 3/3 faster，+4.81% ~ +12.86% |
| linalg_qr | 3/3 faster，+8.90% ~ +9.76% |
| any_dims | same |
| perf_router_gemm | 7 faster / 0 slower，最高 +42.7% |
| indexer_k_quant | 21/21 faster，最高 +19.1% |

pass fixtures 8/8，`repro/test_evidence.py` 5/5。

## 结论

- mm guard 是净收益：目标慢行 0 slower，正向全部保留；
- 与 bmm guard（`677e07f6a`）一起构成“删 store convert + 复制地址链”的共性修复；
- 最终完整 6 轮 Tier0 需在 bmm+mm 合并 build 上重跑（已启动）。

## gated build 复测（`478fde9ad`，6 轮）

```text
mm 慢行 20 行: faster 0, slower 0, same 20
bmm 5 shape × 2 dtype: faster 0, slower 0, same 10
```

即：guard 生效后 RLC-on 与 RLC-off **持平**；对比 P2（无 guard）的
mm 27 行 slower / bmm 5 行 slower，收益是“消除回退”。此前 +8.8% 的
faster 来自被污染的 A 侧，不再引用。
