# 6 轮 Tier0 确认回退的定位记录

本文只记录**已确认**的 6 轮回退（p=0.002165）和初步 IR 定位；没有把
convert 数当性能结论。

## 确认回退

| op | dtype / row | gap | 备注 |
| --- | --- | ---: | --- |
| bmm | float32 105 | -11.11% | 最严重 |
| bmm | float32 79 | -10.30% | |
| bmm | float32 91 | -9.06% | |
| bmm | float32 84 | -3.28% | |
| bmm | float32 92 | -1.44% | |
| conv2d | bfloat16 0 | -6.68% | |
| conv2d | float16 0 | -6.45% | |
| conv2d | bfloat16 1 | -1.01% | |
| topk | float16 13 | -4.73% | |
| topk | bfloat16 13 | -4.69% | |
| topk | float32 13 | -1.78% | |
| flash_mla | bfloat16 0-4 | -3.23% ~ -2.73% | 5 行 |
| mm | float32 27 行 | -2.61% ~ -0.50% | |
| chunk_gdn2 | float16 11 | -1.52% | |

## bmm 的初步 IR 定位

以 `4x98x1024x4096` float32（row 79，-10.3%）为例：

```text
A (RLC off):
  %0 = convert_layout %o_69#0 : 64x32xf32 #blocked1 -> #blocked
  tt.store %o_ptrs_55, %0, %a : ... #blocked

B (RLC on):
  tt.store %o_ptrs_67, %o_81#0, %0 : ... #blocked1
```

- A 有 1 个 store 前 convert（64x32xf32 = 8KB）；
- B 删掉了它，把 store 的 ptr/mask/offset 链复制成 `#blocked` + `#blocked1`
  两套，整数索引指令明显增加；
- 实测 B 慢 10~11%，说明“少 1 个 convert”没有抵消地址链复制的代价。

逐 pass dump（`MLIR_ENABLE_DUMP=1`，从同一 TTIR 重编译）：

```text
Before RLC#1: conv=29, store #blocked5
Before RLC#2: conv=3,  store #blocked1   (RLC#1 后)
Before RLC#3: conv=0,  store #blocked    (RLC#2 后)
final:        conv=0,  store #blocked1   (RLC#3 后)
```

即 convert 是在 **RLC#2/#3 跨多次调用**中被删的，不是单次
`rematerializeWritebackLayout` 的行为。

### 已尝试但回退的 guard

在 `rematerializeWritebackLayout` 加了一个通用 guard：

> one-shot、非 atomic、warp 沿 memory-order 维有 >1 线程的 store，不做
> store remat。

结果：

- pass 级在 A 的最终 TTGIR 上有效（store-remat=1 仍保留 1 个 convert）；
- 但全 pipeline 从 TTIR 重编译仍是 0 convert；
- bmm 6 轮仍 **-12.6%**，没有修复；
- pass fixtures 仍 8/8。

因此该 guard 已回退，源码恢复到 `9b1cb348f`。

## conv2d / topk / flash_mla

- `conv2d`：离线覆盖扫描显示 `changed=1, conv_eq0`（纯布局变化），
  row0 是 32x64x128x128 的大 conv；需要逐 pass 看 store/load 布局。
- `topk`：覆盖扫描 `conv_gt0=1`，row13 是 `[16,1024,256], k=256`；
  需要看是哪条布局/convert。
- `flash_mla`：已深扫，完整 pipeline 只多 2 个 `64x1xi32` 小索引 convert，
  但实测 -3.2%；说明代价不在 convert 字节，而在主布局/指令调度。

## 下一步

1. 对 `bmm` 做逐 pass 的 **RLC#2 vs RLC#3** 对比，定位具体 remat/proposal；
2. 如果确认是“删除 store convert + 复制地址链”，在**该阶段**加成本/结构
   guard，而不是在最后一次 RLC 调用；
3. `conv2d`/`topk` 先看逐 pass IR，再决定是否同一类问题；
4. 所有改动必须在 bmm/conv2d/topk/flash_mla 的正确 record A/B 上验证，
   且不能丢掉 sort/QR/any_dims 的 6 轮收益。

## 重要限制

- 这些回退是 6 轮、correct record、p=0.002 的确认结果；
- 但 `bmm` 的精确机制仍需逐 pass 进一步确认；
- 不要把本文的“初步定位”当成已完成的修复。

## mm 的额外定位（bmm guard 不覆盖）

对 `16x1024x1024x1024` 的 A TTGIR 做 pass 级 phase 消融：

```text
all      conv=0  store #blocked
no_bwd   conv=0  store #blocked
no_store conv=0  store #blocked
no_small conv=1  store #blocked1
```

结论：mm 的 store value convert 是 **small-component solving** 删的，不是
backward remat。因此 `677e07f6a` 的 bmm guard 不会覆盖 mm。

下一步候选：在 `commitIfProfitable` 对“small-component 把 store value/地址链
移到另一布局”的 proposal 加同类约束（one-shot、coalesced store 时保留 convert）。
需要在 guard Tier0 结束后实现/验证，避免与正在运行的 A/B 冲突。
