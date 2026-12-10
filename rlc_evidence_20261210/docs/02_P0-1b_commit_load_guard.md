# 02 P0-1b：commit 层 load 访问 guard

源码：`solveSmallComponents()` 中新增的 `proposalWidensLoadAccess`，在
`commitIfProfitable` 提交 proposal 之前调用。

## 1. 现象

前向传播阶段 `collectProducerClosure` 会检查 load，但
**small-component / 合并后的 proposal** 可以绕过这条路径直接给 load 的指针
chain 改 layout。典型形态（patch 注释中的 coalesce scatter）：

```text
%k_22 = tt.load ... sizePerThread=[4]   // 一个 coalesced load
... 整条 pos chain 都消费它 ...
```

proposal 想把整条 chain 移到 `sizePerThread=[1]`，但 load 本身是 expensive
load、不能跟着改。结果是：

- 原来的 `[4] -> [1]` convert 还在；
- 又新增 gather 结果、vals load 两个 convert；
- 净 convert 从 0 变成 3。

这是“proposal 自己算出来的收益是假的”这一类问题。

## 2. 分析

`commitProposal` 原来只做：

```cpp
bool LayoutPropagation::commitProposal(const Proposal &proposal) {
  bool changed = false;
  for (auto &it : proposal)
    changed |= addSmallComponentEncoding(it.first, it.second);
  return changed;
}
```

它只登记 preferred encoding，不检查 load 的地址/宽度/内存序。而
`collectProducerClosure` 的 load 检查在 proposal 合并、producer closure
扩展之后可能不再覆盖所有被 retag 的指针。

## 3. 验证

- `verification/pass_results_after_p0.txt`：
  `upsample_gather: small_on=1`（没有复现 B 的 1→13）、
  `conv_backward_input_grad: small_on=0`（没有复现 1→5）。
- `repro/test_evidence.py`：
  `[PASS] upsample final TTGIR replay does not reach 13`、
  `[PASS] conv final TTGIR replay does not reach 5`。
- 该项没有单独的端到端时间 A/B；它是**防御性 guard**，通过 pass 级
  fixture 证明没有把已知坏形态放进来。

## 4. 改动

在 `commitIfProfitable` 里新增：

```cpp
auto proposalWidensLoadAccess = [&](const Proposal &proposal) {
  for (auto &it : proposal) {
    for (Operation *user : it.first.getUsers()) {
      auto loadOp = dyn_cast<LoadOp>(user);
      if (!loadOp || loadOp.getPtr() != it.first)
        continue;
      Attribute target = getProposalEncoding(proposal, it.first);
      // 1) memory order 变了 -> 拒绝
      // 2) 真实地址撑不起更宽的访问 -> 拒绝
      if (currentOrder.front() != targetOrder.front())
        return true;
      if (widensPastRealContiguity(axisInfoAnalysis, it.first,
                                   ptrType.getElementType(), target))
        return true;
    }
  }
  return false;
};
```

并把它放在 scatter/decoalesce 检查旁边，无条件执行。

## 5. 结果

- 与 P0-1 一起，`sort_sweep small_on=5`、`upsample/conv` 的坏形态没有复现。
- 没有观察到新的 pass 级回退；`repro/test_evidence.py` 5/5。
- 该 guard 与 `proposalAmplifiesScatterStore` 有部分逻辑重叠，但分别覆盖
  store 和 load，保留了可读性。

## 6. 进一步空间

- 该 lambda 只检查 `loadOp.getPtr() == it.first`，即 proposal 直接包含指针；
  如果指针经 `addptr`/`broadcast` 间接产生，仍可能漏。后续可复用
  `AccessShape` 沿 chain 走到真正的 load/store/atomic。
- 可以把 `proposalWidensLoadAccess` 与 store/atomic 的 guard 合并成一个
  `proposalViolatesAccessShape`，减少重复遍历。
