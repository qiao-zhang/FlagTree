# 10 在 PPU 平台上的进一步优化空间

> 本文区分三类内容：
> 1. **已验证结论**（有本轮数据/IR）；
> 2. **待验证候选**（有原始 full_1201 数据，但仍是 `replay_fallback`）；
> 3. **架构建议**（基于源码与 pipeline 的推断，需要后续实验）。
> 不要把第 2/3 类当成已证明的收益。

## 10.0 方法论修正：convert 数量 ≠ 性能

`ttg.convert_layout` 只是一个 IR 计数：

- 它可能走 register、shared memory，或被后续 pass 消掉；
- 布局变化会同时改变 load/store coalescing、reduce 线程分布、shared
  占用与 occupancy；
- 因此 **convert 变少可能更慢，convert 变多也可能更快**。

本轮的 `convolution_backward` 12 个“convert +3~+5”变体就是例子：它把
16x128 的 load/reduce 链移到 `[1,32]`（reduce 轴 32 线程），代价是 16x1
索引链多 5 个 convert。哪个更快必须用 GPU 计时，不能由 convert 数决定。


## 10.1 已修复算子的剩余空间

### perf_sort（当前 +4.1% ~ +11.8%）

已做：

- sweep 写回不再删 scatter convert（P0-1/P0-3）；
- hist kernel reduce 轴从单线程变成 32 线程（P1）。

仍可做（按 ROI 排序）：

1. **hist kernel 的 warps/元素数**：当前 B 是
   `spt=[1,4], threadsPerWarp=[1,32], warpsPerCTA=[1,4]`。
   可以扫描 `warpsPerCTA`（4 vs 8）和 `spt`（1/2/4），看 shared/occupancy
   与 reduce 的平衡；这需要 PPU 上的 A/B 扫描，不能只看 TTGIR。
2. **sweep 的间接写**：sweep 仍是数据相关 scatter，当前只是“不删 convert”。
   如果能证明 `pos` 的分段连续性，可以把多次 scalar store 合并成 vector
   store；这需要更强的地址分析（`findAddressPitch`/reach 预算）。
3. **TLE `select-encodings` 的稳定性**：sort 与 any_dims 都出现过“RLC 输出
   的副本被 TLE 拿去翻布局”。如果 pipeline 层能保证 RLC 输出没有
   半套地址链复制，sort 可能再拿到一点稳定收益。
4. **默认开启前的回归门禁**：sort 是 Tier0 关键算子，任何后续 RLC 改动都应
   把 `perf_sort` 的 sweep/hist 两个 kernel 的 IR 断言加入测试。

### linalg_qr（当前 +8.1% ~ +9.5%）

已做：`_geqrt_mcta_kernel` 的 convert 从 6 降到 5（A 6、B 5）。

仍可做：

1. **剩余 5 个 convert、10 个 reduce**：可以逐个看哪些是 layout 边界、
   哪些是 shared memory round trip；对可重算的地址/mask 链继续做 remat。
2. **reduce 轴线程化**：QR 的 reduce 形状有 64/32 维，P1 的
   `axisSize>=64` 规则只覆盖部分；可以评估更细的 per-lane 串行长度规则。
3. **shared/occupancy**：QR 是 shared 敏感算子；任何 convert 删除都要同时
   看 shared 变化，避免“少一个 convert 但 shared 翻倍”。
4. **MMA 路径**：`mcta` kernel 是否能用 MMA/wgmma 替代部分 FMA reduce，
   属于 kernel 级优化，超出 RLC 范围，但收益可能更大。

### any_dims（当前 +0.05%，已基本持平）

已做：非 MMA 函数不再启用 dup-load remat；B 变成 0 convert、单一 `[32,1]`。

仍可做（ROI 较低）：

1. **访存向量化**：`vals` 是 32×256 bf16，连续维是 256；可以检查是否能用
   更宽的 vector load（受 mask/边界限制）。
2. **mask 消除**：`output_mask`/`reduce_mask` 在形状整除时可以简化；
   这更像 kernel 生成器的工作，不是 RLC。
3. 该算子现在与 A 持平，继续投入的优先级低于 sort/QR 和未确认回退。

### mv / mul（1 轮复测无确认回退）

- `mv` bfloat16 3 轮：-2.3%~+3.7%，无确认回退。
- `mul` bfloat16 3 轮：所有行约 ±4%，无确认回退。
- 这两个算子的进一步空间主要是 elementwise 向量化和 broadcast 布局，
  与 RLC 关系不大。

### conv_backward 的 +5：按性质估算（仍需实测）

完整 pipeline 的 new TTGIR 只新增 **5 个 `16x1xi32` 索引 convert**（每个 64 B，
合计约 320 B）；单 pass 里那 4 个 16x128 大张量 convert 已被后续 pass 消掉。
也就是说，convert 数的 +5 主要是小索引，而非大张量。

主布局从 `[16,2] order[0,1]` 变成 `[1,32] order[1,0]`：

- `order[1,0]` 让 16x128 的 dim1（行主序连续维）成为最快维，load 更可能
  coalesced；
- reduce 轴从 8 lane（2 threads × 4 warps）变成 128 lane，f64 的跨线程/shared
  归约可能更贵。

所以它**可能更快，也可能更慢**：5 个小 convert 的代价很小，主布局的
coalescing/reduce 才是决定因素。已把 12 个正增量 cache hash 映射到
**20 个 benchmark 行**（全部 `torch.float64`，input8..input47），清单在
`verification/offline_ir_gate_scan/conv_positive_rows.tsv`。Tier0 结束后
先测这些行，再决定是否需要改代码。

> 本轮曾尝试 4 种 commit 层 convert 预算 guard，均因“只追 convert 数、
> 没有计时证据”而回退；当前源码恢复到 `9b1cb348f`，不保留未验证的 guard。

## 10.2 仍需正确 record 复跑的回退候选原始 `full_1201` 的 key-op 行（全部 `replay_fallback`，只能作线索）：

| op | dtype | gap | gate |
| --- | --- | ---: | --- |
| flash_attn_varlen_func | float16 | -6.81% | changed |
| conv2d | bfloat16 | -6.65% | changed |
| persistent_topk | float32 | -6.17% | changed |
| flash_mla | bfloat16 | -3.36% | changed |
| router_gemm | bfloat16 | -1.21% | changed |

建议：

1. 用 `--record runs/ppu/all_1104/base` 对这几个 op 做 3~6 轮正确复跑，
   先确认是否真实回退；
2. 对确认回退的 op，用 `ir_gate.py --stage ttgir` 或逐 pass dump 定位
   是 RLC 哪一次调用、哪个 phase；
3. 优先看 `conv2d`（conv 家族 severe 34 行、median -22.0%）和
   `persistent_topk`（reduction 家族），它们与 P0 的 store/atomic guard
   最相关。

## 10.3 RLC 增强本身的增强（架构层）

### A. 统一 `AccessShape`（最高优先级）

当前 guard 分散在：

- `proposalAmplifiesScatterStore`；
- `proposalDecoalescesContiguousStore`；
- `proposalWidensLoadAccess`；
- `widensPastVectorAccess`；
- `storeRetagCoalesces`；
- atomic 的 `getStoreThreadParallelism`。

问题：每个 guard 只看一部分（load-only / weak proposal / atomic-only），
所以总会漏掉某个 phase 或某种 kernel。

建议：定义三态 `AccessShape`：

```text
ProvedGe      地址可证明连续，宽度 >= target
Unknown       无法证明
ProvedScatter 明确数据相关/非连续
```

让 load、store、atomic、gather 共用同一个“encoding 变化 + 地址形状”判定，
而不是继续为下一个 kernel 加特判。

### B. commit 层的净 convert / shared 预算

现状：`commitProposal` 只登记 preferred encoding；收益判断在
`commitIfProfitable`，而且是分散的。

建议：

- 在 commit 前做一次 dry-run：统计 proposal 会新增/删除的 convert 数；
- 规则：`added <= removed`，且 shared 不增加（或增加不超过阈值）；
- 对 loop-resident 的 added 加权（每轮都付）；
- 输出 `ttg.rlc.conv_delta` / `shared_delta` attr，便于测试断言。

注意：本轮已经证明“单纯的 convert-budget 在 reduce 剪枝层是 no-op”；
预算必须放在 **commit/remat 层**，而不是候选剪枝层。

### C. 地址链复制的不变量

any_dims 的教训：RLC 可以复制地址/mask 链，但 load 不跟着走，留下
“半套复制”，再被 TLE 利用。

建议在 remat/rewrite 后加 invariant：

```text
如果一个 load 的 ptr/mask 链被复制到 encoding E，
那么 load 本身也必须能到 E，或复制被拒绝。
```

实现上可以在 `rewriteSlice`/`getRematerializableSlice` 里检查
“root load 是否在 slice 中且被重写”。

### D. pipeline 位置与稳定性

RLC 在 `make_ttgir` 里运行 3 次，中间夹 `TleSelectEncodings`、
`optimize-thread-locality`、`accelerate-matmul`。RLC 的输出会被后续 pass
再次改写，导致“单 pass 正确、全 pipeline 错误”。

建议：

- 固定 RLC 与 TLE select-encodings 的相对顺序；
- 或者让 RLC 在最后一次调用后做一次“布局冻结/校验”；
- 至少在 CI 里加“RLC 输出经后续 pass 后 layout 不变”的回归测试
  （any_dims 就是反例）。

### E. 成本模型单位

`getConvertUnitCost = 32 * bytes`，loop weight 是 `8^depth`；两者单位不完全
一致。建议统一成：

```text
cost = 32 * bytes + 64 * barriers + shared_bytes_penalty
```

并且把 PPU 的 shared memory bank/占用率纳入，而不是只看 convert 数。

### F. 子开关与默认开启

- 增加 `enable-rlc-enhance-duplicable-load-remat` 独立开关；
- 保持 `FLAGTREE_RLC_ENHANCE` 默认关闭，直到：
  1. 6 轮 Tier0 无新回退；
  2. sort/QR/any_dims 的真实复跑稳定；
  3. 本文 10.2 的候选回退确认清零或可接受。

## 10.4 建议的后续优先级

| 优先级 | 工作 | 预期收益 | 风险 |
| --- | --- | --- | --- |
| P0 | 完成 6 轮 Tier0（`--op-timeout 7200`） | 决定能否默认开启 | 耗时长 |
| P1 | conv2d / persistent_topk / flash_mla 正确复跑 | 确认是否还有真回退 | 中 |
| P1 | 统一 `AccessShape` | 减少“按下葫芦浮起瓢” | 中高（改动大） |
| P2 | commit 层净 convert/shared 预算 | 防止 future regression | 中 |
| P2 | 地址链复制 invariant | 修 any_dims 类问题 | 低 |
| P3 | sort hist warp/spt 扫描、QR MMA 化 | 额外性能 | 需要 kernel 级实验 |

## 10.5 风险与限制

1. 本轮所有真实复跑是 1 轮，`verdict=undecided`；不能把 +0.05% 当作
   统计显著的“提升”，只能当作“回退消失”。
2. 原始 full_1201 的 severe 数据全部 `replay_fallback`，gap 混有 autotune
   config 差异；10.2 的候选必须正确复跑后才能定性。
3. 没有 SASS/hgbin；sort/QR 的 shared/occupancy 结论是从 TTGIR 推断的。
4. `TleSelectEncodings` 的行为不在本仓库 RLC 代码内；pipeline 稳定性建议
   需要和 TLE owner 一起确认。
