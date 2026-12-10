# 09 被证伪并移除的尝试（4 个 no-op）

记录这些是为了避免下一个 agent 重复踩坑。共同结论：**any_dims 的根因不在
候选剪枝、也不在 backward propagation，而在 duplicable-load remat。**

## 9.1 `resolveConflicts` 末尾的 load-order guard

**想法**：如果 load 结果经透明 op 到达 reduce/scan，且候选 encoding 改变了
memory order，就恢复原始 load encoding。

**验证**：真实复跑 `any_dims` 仍为 -68.6%；B TTGIR 仍是 `[1,32]`。
原因是 `resolveConflicts` 看到的“原始 encoding”已经是 `[1,32]`，恢复是
no-op。

**处理**：删除。记录在 `implementation/P2_attempt.md`。

## 9.2 reduce 轴剪枝上的 convert-budget guard

**想法**：对 P1 的 reduce 候选剪枝，若剪枝后的最佳候选比剪枝前的最佳候选
更贵（`bestAfter > bestBefore`），就放弃剪枝。

**实现**：用 `getDefiningOpConversionCost` + `getUseConversionCost` 估价，
插在 `resolveConflicts` 的 `shared` 计算之后。

**验证**：
- `verification/pass_results_after_p2_budget.txt` 与
  `pass_results_after_p2_clean.txt` **逐行相同**；
- any_dims 真实复跑仍 `-68.6%`；
- 单 pass `run_rlc_pass` 仍 conv=4。

**原因**：any_dims 的 `[1,32]` 不是 reduce 剪枝产生的，而是 remat 复制地址链。
预算 guard 在错误的层。

**处理**：删除。

## 9.3 `addBackwardEncoding` 的 memory-order guard

**想法**：禁止 backward propagation 把 load 的指针/mask 链推到与访问
memory order 不同的 encoding。

**验证**：加入后 any_dims 单 pass 仍 conv=4，全 pipeline 仍在 RLC#2 翻转。
`findMemoryAccess` 命中了 load，但 `[1,32]` 候选来自 remat 之后的重写，
不是 propagation 种子。

**处理**：删除。

## 9.4 `isDuplicableLoadInEncoding` 内部的 non-MMA slice 限制

**想法**：只允许 MMA / MMA slice 目标的 duplicable load。

**验证**：加入后 any_dims 仍 conv=4。原因：`enableDuplicableLoadRemat=true`
还会启用 AxisInfo，并改变整条 remat 路径的行为；仅拒绝单个 load 不够。
真正有效的是**按函数**决定是否启用整个 dup-load 路径（见 08）。

**处理**：删除，改为 `functionHasMmaEncoding(funcOp)` 函数级 scope。

## 经验总结

1. **先看完整 pipeline，不要只看单 pass**：RLC 运行 3 次，TLE 在中间。
2. **用消融确认变量**：`--enable 0/1` + 四个子 phase 的组合能快速定位到
   `duplicableLoadRemat`。
3. **no-op guard 要及时删**：否则会积累死代码，并让后续归因更困难。
4. **每次改动都要有对照**：pass fixture、单 pass IR、真实复跑，三者缺一不可。
