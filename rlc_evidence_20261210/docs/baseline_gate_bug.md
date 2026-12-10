# 严重问题：bmm guard 未按开关生效，污染 RLC-off 基线

## 现象

最终 6 轮 Tier0（build `bd1fd75bb`）出现异常结果：

- `vllm:moe_sum` `[10000,1,65536]` bf16/fp16：A 61.74ms，B 1.25ms（+4840%）；
- `main:conv2d` 部分行 +200%；
- 302 行 `replay_fallback`、363 行 undecided（P2 run 分别是 27 / 22）；
- 89 slower（P2 是 44），含 `bmm row8 -24.4%`、`swiglu row4 -14.9%`。

## 复现

用空闲 GPU、正确 record（`runs/ppu/all_1104/base`）、6 轮、无 replay：

```text
vllm:moe_sum [10000,1,65536] bfloat16
  A (RLC off) 61.7446 ms
  B (RLC on)   1.2497 ms
  gap +4840.8%  p=0.0022  rounds=6  flags=(none)

同一 shape，P2 build (9b1cb348f) 的 6 轮：
  A 1.2482 ms   B 1.2484 ms   same
```

A 侧的 61.7ms 与 record 原始 run（Nov build，RLC off）的 1.248ms 相差 49x，
说明 **RLC-off 基线被改坏**，不是 RLC-on 的收益。

## 根因

`677e07f6a`（bmm guard）加在
`LayoutRematerialization::backwardRematerialization(ConvertLayoutOp)` 里，
该函数在 `enable-rlc-enhance=0` 时也会执行（baseline backward remat）。

guard 只检查 “one-shot、blocked→blocked、目标 store 的 value/ptr”，
没有检查 enhancement 开关，因此把 **RLC-off 基线**里本可以消掉的 convert
也保留了，导致 moe_sum 这类 kernel 保留坏布局（49x 慢）。

## 修复

在 guard 外层加开关条件：

```cpp
if ((enableStoreLayoutRemat || enableDuplicableLoadRemat) &&
    isa<BlockedEncodingAttr>(targetType.getEncoding()) && ...)
```

RLC off 时两者均为 false，pass 恢复原始行为。

## 影响

- 最终 Tier0（`tier0_final`）作废，需在修复后的 build 上重跑；
- `bmm guard` 当时的 A/B（A 侧也带 bug）不可信，需重测；
- `mm` 候选的 A/B 是在含该 bug 的 build 上做的，A 侧可能被污染，
  需在修复后复测；
- P0/P1/P2 的 `9b1cb348f` 不含该 guard，P2 结论不受影响
  （moe_sum P2 A=B=1.248ms 可证）。

## 修复验证（gated build `478fde9ad`）

```text
moe_sum [10000,1,65536] bf16 6 轮: A 1.2485ms  B 1.2489ms  same（p 无差异）
mm 慢行 20 行:                   same 20
bmm 5 shape × 2 dtype:           same 10
sort 3 行:                       +4.03% / +11.79% / +11.84%
QR 3 行:                         +8.32% / +9.42% / +9.45%
any_dims:                        same
router_gemm 10 行:               7 faster / 0 slower，最高 +42.7%
indexer 21 行:                   11 faster / 9 same / 1 undec，最高 +6.0%
```

即：A 侧恢复；mm/bmm 的“收益”实际上只是把 P2 的回退拉回持平；
indexer 的真实收益是 1.01x-1.06x（此前 21/21、+19.1% 也是 A 污染导致的虚高）。
gated build 的完整 Tier0 已重新启动（`/tmp/opencode/tier0_gated`）。
