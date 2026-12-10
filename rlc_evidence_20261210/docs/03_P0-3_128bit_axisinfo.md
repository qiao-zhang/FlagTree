# 03 P0-3：`widensPastVectorAccess` 的 128-bit 早退

源码：`widensPastVectorAccess(ModuleAxisInfoAnalysis *axisInfo, Value ptr, ...)`。

## 1. 现象

sort `sweep` 的写回是一个数据相关 scatter。P0 之前，B 把写回布局从
`sizePerThread=[1]` 改成 `spt=[4]`：

```text
A: #blocked1 = spt=[1] threads=[32] warps=[4] order=[0]
B: #blocked  = spt=[4] threads=[32] warps=[4] order=[0]
```

`spt=[4]` 让每条 lane 写 4 个逻辑元素，但地址来自前缀和 `pos`，真实地址
并不连续。结果是未合并的 scatter，`perf_sort` 约 -96.6%。

## 2. 分析

旧实现：

```cpp
unsigned current = getContigAlongMemoryOrder(ptrType);
unsigned target  = getContigAlongMemoryOrder(ptrType.cloneWithEncoding(targetEncoding));
if (target <= current || current * bits < kMaxAccessBits)
  return false;
```

`current=1`、`bits=32` 时 `current*bits=32 < 128` 直接 `return false`。
这个函数的语义是“**是否越过了当前向量访问宽度**”，返回 false 等于告诉
调用方“安全”，于是连 AxisInfo 都不查就放行了 1→4 的 scatter 扩宽。

注释里写得很清楚：

> A narrow per-thread access (e.g. 32-bit x 1) used to return early because it
> was not a full 128-bit vector. That skipped AxisInfo entirely, so a scatter
> store could be widened from 1 to 4 unchecked.

## 3. 验证

- `verification/pass_results_after_p0.txt`：
  `sort_sweep: input=4 all_off=5 small_on=5`，写回 convert 不再被删。
- `ir/sort_sweep.a.ttgir` / `.b.ttgir` 的布局对比（见 01）。
- 真实复跑中，P0 之后 1024×1024 的 A/B `sweep` TTGIR `diff -rq` 为空。
- 该项没有单独的时间 A/B；它和 P0-1 共同决定 sweep 是否安全。

## 4. 改动

去掉窄访问的早退，先查真实 contiguity，再决定：

```cpp
if (target <= current)
  return false;
SmallVector<unsigned> order = getOrderForMemory(ptrType);
AxisInfo *info = axisInfo ? axisInfo->getAxisInfo(ptr) : nullptr;
if (!info || order.empty())
  return current * bits >= kMaxAccessBits;

int64_t contiguity = std::min<int64_t>(
    info->getContiguity(order.front()), ptrType.getDimSize(order.front()));
if (contiguity <= int64_t(current))
  return true;  // 真实地址是 scatter/比 layout 更窄 -> 拒绝扩宽

if (current * bits < kMaxAccessBits)
  return false; // 真实连续、只是窄 -> 允许安全扩宽
```

关键点：

- `contiguity <= current` → 地址撑不起更宽的访问，返回 `true`（不安全）。
- `contiguity > current` 且当前是窄访问 → 返回 `false`（可以安全扩宽）。
- `current*bits >= 128` 的原有逻辑保持不变。

## 5. 结果

- sort sweep 的 1→4 扩宽被拒绝，写回保持 `spt=[1]` 的 convert 形态。
- pass 级 `small_on=5`，`repro/test_evidence.py` 5/5。
- 与 P0-1 一样，单独修 P0-3 不足以让 sort 回正（剩余 hist kernel 问题在 P1）。

## 6. 进一步空间

- `getContiguity(order.front())` 取的是 `order.front()`，对多维布局不一定
  等于真实访存维；后续可以用 `findAddressPitch`/AxisInfo 的完整 order 逐维
  判定。
- 可以把“layout 宽度”和“真实 contiguity”统一进 `AccessShape`，避免
  `current*bits` 这种魔数门槛。
