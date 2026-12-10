# mm small-component store guard（候选，未编译）

## 背景

mm 的 store value convert 是 **small-component solving** 删的：

```text
all      conv=0  store #blocked
no_bwd   conv=0  store #blocked
no_store conv=0  store #blocked
no_small conv=1  store #blocked1
```

因此 `677e07f6a` 的 backward-remat guard 不覆盖 mm。

## 候选改动

`commitIfProfitable` 增加 `proposalHitsOneShotMatmulStore`：

- proposal 值（或它经 convert 后的 store）是 one-shot、非 loop 的 store；
- store ptr 的 memory-order 维有 >1 线程（warp coalesced）；
- store value 的 producer cone 在 4 跳内到达 `tt.dot`；
- proposal 的 target encoding 与当前 store value/ptr 不同 → 拒绝 proposal。

目的：保留 matmul epilogue 的 blocked→blocked convert，避免 small-component
复制 store 地址链后被 CSE 合并成差布局。

## 状态

- patch：`implementation/mm_guard_candidate.patch`；
- **未编译、未安装、未测试**；
- 当前完整 Tier0（bmm guard build）仍在跑，为避免污染 A/B，未重装。

## Tier0 结束后的验证顺序

1. 构建/安装候选；
2. `verify_pass.py` 8/8、`repro/test_evidence.py` 5/5；
3. mm 慢行 6 轮 A/B；
4. sort/QR/any_dims 6 轮；
5. router_gemm/indexer 6 轮；
6. 若 mm 改善且正向不丢，提交；否则回退候选。

## Pass 级验证（候选，临时包）

用临时 wheel（未安装到 site-packages）验证：

```text
mm 16x1024x1024x1024:
  candidate conv=1  store #blocked1   （保留 convert）
verify_pass.py: 8/8 PASS
```

第一次实现漏了 `producerConeReachesDot` 穿过 `ConvertLayoutOp`，导致 mm 仍
conv=0；补上后命中。正式 mm 6 轮计时仍需等完整 Tier0 结束、安装候选后执行。

## 全 pipeline 编译验证（候选，临时包）

从 A 侧 TTIR 用候选包重编译（`compile_ttir.py`，RLC=1）：

```text
mm  16x1024x1024x1024: candidate conv=1, store #blocked1
     A conv=1, P2 B conv=0   -> 候选在完整 pipeline 保留了 convert
topk 161024256x256:    candidate conv=11 (P2 B 11)
conv2d 32x64x128x128..: candidate conv=2  (P2 B 2)
flash_mla 1024:        candidate conv=9  (P2 B 9)
```

即：

- 候选对 mm 的期望行为在完整 pipeline 成立；
- 对 topk/conv2d/flash_mla 的 convert 数没有副作用，它们是独立问题。

正式计时仍需等 guard Tier0 结束后安装候选。
