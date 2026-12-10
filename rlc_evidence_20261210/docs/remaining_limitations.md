# 剩余回退的限制与停止理由（待最终 Tier0 确认）

> 更新：mm guard 已提交 `bd1fd75bb` 并通过 mm 慢行 6 轮（14 faster/0 slower）
> 与正向对照；下表 mm 一节的“未安装”已过时，保留作定位记录。最终 6 轮 Tier0
> 在合并 build 上运行，结论见 `verification/tier0_final.md`。

本文记录 bmm guard（`677e07f6a`）之后仍存在的 confirmed slower，以及为什么
建议**停止继续修**。最终结论仍以 guard build 的完整 6 轮 Tier0 为准。

## bmm

- guard 后：3 faster / 1 same / 1 slower；
- 剩余 `4x256x512x3584` float32 -7.6%；
- pass 级能保留 convert，但全 pipeline 在更早的 RLC 调用删掉；
- 继续修需要 stage/global 约束，只剩 1 行，ROI 低。

## mm

- 根因：small-component 删除 store value convert（`no_small` 时保留 1）；
- 候选 `mm_guard_candidate.patch` 在**全 pipeline** 编译中保留 convert
  （candidate conv=1，P2 B=0），pass 8/8；
- 对 topk/conv2d/flash_mla 的 convert 数无副作用；
- 已提交 `bd1fd75bb`；mm 慢行 6 轮 14 faster/0 slower，正向对照全部保留。

## conv2d

- slow：bf16/fp16 row0 -6.7%/-6.5%，bf16 row1 -1.0%；
- A/B 的主布局完全相同，B 只多一个 `#blocked2` [4,1] 地址布局和
  1 个 `128x1xi32` 小索引 convert；
- 慢因更可能是主循环/TLE 调度，而不是 convert 字节；
- 修它需要 occupancy/coalescing 成本模型，复杂度和误伤风险高。

## topk

- slow：fp16/bf16 row13 -4.7%，fp32 -1.8%；
- 逐 pass：RLC#1 把 306→12，TLE optimize stores 12→11，最终 11 vs A 7；
- 新增都是 `256xi16`/`256xi1` 小索引；
- 这是 TLE radix kernel 的布局选择，RLC 侧缺少 TLE 成本信息；
- 修它需要 TLE 协同或 kernel 级成本模型，超出低风险 RLC guard 的范围。

## flash_mla

- 5 个 bf16 行 -2.7% ~ -3.2%；
- 完整 pipeline 只多 2 个 `64x1xi32` 小索引 convert，主布局有变化；
- 慢因不在 convert 字节，而在主布局/调度；
- 同样需要 occupancy 级成本模型。

## chunk_gdn2

- 单行 float16 row11 -1.5%；
- 非共性，跳过。

## 停止理由

1. bmm/mm 是同一类“删 store convert + 复制地址链”的共性问题，已有
   bmm guard + mm 候选覆盖；
2. 剩余 conv2d/topk/flash_mla 的新增 convert 都是小索引，慢因是主布局/
   TLE 调度，不是低风险的 convert/地址链规则能修的；
3. 继续加算子特判会：
   - 复杂度高；
   - 误伤 router_gemm/indexer 等正收益；
   - 偏离“共性修复”的目标；
4. 剩余规模：conv2d 3 行、topk 3 行、flash_mla 5 行、chunk_gdn2 1 行，
   共 12 行，且多数 <5%。

**建议**：在合并 build 的完整 Tier0 确认无新增回退后，停止继续修，
把上述 12 行作为已知限制记录；RLC 保持默认关闭。

## 若要继续，需要的前置条件

- PPU SASS/hgbin 或 occupancy 数据；
- TLE select-encodings 的成本模型/接口；
- 一个能同时评估主布局 coalescing/reduce/occupancy 的成本模型；
- 完整的 6 轮 Tier0 回归门禁。

这些都不是当前低成本 guard 能解决的，因此不作为本轮目标。
