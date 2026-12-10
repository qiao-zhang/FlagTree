# 07 P1：reduce 轴线程化

源码：`resolveConflicts()` 中 reduce/scan 候选剪枝，新增 `loopCarriedPartners`
与 `preferThreadedAxis`。

## 1. 现象

P0 之后，sort 的 sweep 已经安全（A/B IR 一致），但 `perf_sort` 仍然 -96.6%。
剩下的差异在 `compute_global_hist_kernel`：

```text
# P0 之后（P1 之前），verification/single_op_replay_after_p0.md
A: #blocked [1,1] threadsPerWarp=[1,32] warpsPerCTA=[1,4]
B: #blocked [1,1] threadsPerWarp=[32,1] warpsPerCTA=[4,1]
```

reduce 轴是 dim 1（宽度 1024）：

- A 在 reduce 轴上有 **32 个线程**，每个 lane 处理 1024/32/4 ≈ 8 个元素；
- B 在 reduce 轴上只有 **1 个线程**，每个 lane 串行处理约 256 个元素。

这就是 sort 约 29 倍慢的直接原因。

QR 的 pass 级现象：P0 后 `linalg_qr_geqrt small_on=8`，比输入 6 多 2 个
convert；真实复跑约 -50%。

## 2. 分析

原来的 reduce 冲突规则只约束 **warps**：

```cpp
// 旧的“最少 reduce 轴 warps”规则
fewestWarps = min(warpsPerCTA[axis])
keep = { enc | warpsPerCTA[axis] <= fewestWarps }
```

但 `warpsPerCTA[axis]` 小，并不代表 reduction 快：

- 如果 `threadsPerWarp[axis]` 也只有 1，整个 reduce 轴会被压到单 lane 串行；
- sort 的 hist kernel 正是 `threadsPerWarp=[32,1]`（dim 1 只有 1 个线程）。

另外，`scf.for` 的结果和 region iter arg 是同一个类型槽，`rewriteForOp`
会把它们绑在一起；如果只对其中一个值做候选剪枝，二者可能解析到不同
encoding，导致 IR 非法或额外 convert。原代码只在单值上做剪枝。

## 3. 验证

- `verification/pass_results_after_p1.txt`：
  ```text
  sort_sweep:       small_on=5   （保留写回 convert）
  linalg_qr_geqrt:  input=6 small_on=5   （不再新增 convert，P0 后是 8）
  polar:            small_on=2   （没有删安全 convert）
  batch_norm:       small_on=0   （正向对照保持）
  ```
- 真实复跑（P1 阶段，1 轮）：
  ```text
  perf_sort: +2.5% / +10.7% / +11.5%   （P1 前 -96.6%）
  linalg_qr: +8.99% / +9.02% / +7.65%  （P1 前约 -50%）
  any_dims:  仍然 -68.5%                （留给 P2）
  ```
- 最终代码复跑：sort `+4.06/+11.81/+11.83`，QR `+9.48/+9.42/+8.07`。

## 4. 改动

1. 新增 `loopCarriedPartners(value)`：把 `scf.for` 的 result 与 region iter arg
   视为同一个 component，剪枝时一起处理。
2. 在统计 `fewestWarps/mostWarps` 时同时统计 `mostThreads =
   max(threadsPerWarp[axis])`。
3. 当 `axisSize >= 64 && mostThreads >= 16` 时，拒绝 `threadsPerWarp[axis] < 16`
   的候选；然后再应用原来的“最少 warps”规则。
4. 对 component 里每个 member 求候选交集 `shared`；如果某个 member 没有
   候选，就放弃整个 component，交给 cost model。

核心逻辑：

```cpp
bool preferThreadedAxis = axisSize >= 64 && mostThreads >= 16;
...
if (preferThreadedAxis && axis < threads.size() && threads[axis] < 16)
  continue;   // 拒绝单线程 reduce 轴
...
if (axis >= warps.size() ||
    (avoidReplication ? warps[axis] >= wanted : warps[axis] <= wanted))
  keep.push_back(enc);
```

## 5. 结果

sort `compute_global_hist_kernel` 的 reduce 操作数变为：

```text
B: #blocked = spt=[1,4] threadsPerWarp=[1,32] warpsPerCTA=[1,4] order=[1,0]
```

reduce 轴 32 个线程，1024 宽归约不再单 lane 串行。

QR 的 `_geqrt_mcta_kernel` convert 数从 6 降到 5（A 6、B 5），真实复跑
+8%~+9%。

## 6. 进一步空间

- `axisSize >= 64`、`threads >= 16` 是经验阈值。更准确的做法是按
  “每 lane 串行元素数 = axisSize / (threads × warps)”判定；例如
  `any_dims` 的 256/(1×8)=32 就不该触发，而 sort 的 1024/(1×4)=256 应该触发。
  本轮曾尝试 convert-budget guard，但对 any_dims 无效（根因在 P2）。
- 可以继续调 `warpsPerCTA`：sort hist 现在是 `wpc=[1,4]`，是否能用到 8 warps
  取决于 occupancy/shared；需要 A/B 扫描。
- QR 的 10 个 reduce 仍有优化空间，见 10。
