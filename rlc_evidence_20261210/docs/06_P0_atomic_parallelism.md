# 06 P0 atomic：拒绝降低线程并行度的 atomic retag

源码：`solveSmallComponents()` 的 atomic 分支，配合
`getStoreThreadParallelism(RankedTensorType type)`。

## 1. 现象

atomic 目标被 retag 后，**每线程宽度可能不变，但参与协作的线程变少**。
例如：

```text
1-D #blocked { spt=[1], threadsPerWarp=[32], warpsPerCTA=[8] }
  -> slice<dim=1, parent=2-D #blocked>
```

1-D 时一个 atomic 有 32×8 个线程参与；改成 2-D slice 后，沿某一维只剩
1 个线程，等效于把 16-way atomic 变成 1-way，归约会串行化。

在 sort 的写回里，atomic 并行度是 sweep/hist 之外的另一条潜在退化路径；
`single_op_replay_after_p0.md` 记录：

> The atomic parallelism guard alone did not change this TTGIR, so the layout
> comes from an earlier propagation/conflict-resolution phase.

也就是说，它没有修掉 sort 的主因，但它是正确的防御。

## 2. 分析

原 atomic 分支只检查了：

- `preservesWritebackMemoryAccess(...)`；
- `widensPastVectorAccess(...)`。

这两个都关注“地址/宽度”，不关注**线程并行度**。而
`getStoreThreadParallelism` 计算的是：

```cpp
parallelism *= min(shape[d], threadsPerWarp[d] * warpsPerCTA[d])
```

即每个维度上真正参与访问的线程数乘积。retag 到 slice 后，某个维度的
`threadsPerWarp * warpsPerCTA` 可能从 32 降到 1，parallelism 随之下降。

## 3. 验证

- `verification/pass_results_after_p0.txt`：
  `sort_sweep small_on=5`、`polar small_on=2`、`batch_norm small_on=0`
  —— 没有把正向优化打掉。
- `single_op_replay_after_p0.md` 明确记录：atomic guard 没有改变 sort 的
  hist TTGIR，主因是 reduce 轴（后来由 P1 修）。
- `repro/test_evidence.py` 5/5。

该项没有单独的端到端时间数字；它是**防止 atomic 被 retag 到低并行度**的
安全 guard。

## 4. 改动

在 atomic 的 `collectOperand` 之前增加：

```cpp
auto targetValType = valType.cloneWithEncoding(encoding);
if (getStoreThreadParallelism(targetValType) <
    getStoreThreadParallelism(valType))
  return false;
```

即：只要目标布局的线程并行度比当前低，就不接受这个 proposal。

## 5. 结果

- atomic 目标不会再被 retag 到“每线程宽度相同、但协作线程更少”的 slice。
- 对 sort/QR/any_dims 的最终数字没有直接影响；P1/P2 才是主因。
- pass 级正向对照（polar/batch_norm）保持。

## 6. 进一步空间

- `getStoreThreadParallelism` 只按 shape × layout 估算，没有考虑 mask/边界；
  后续可以结合 AxisInfo 的 mask alignment。
- 可以把“并行度”并入统一的 `AccessShape`，让 load/store/atomic 用同一个
  成本项，而不是分别有 `storeRetagCoalesces` 和 atomic 分支。
