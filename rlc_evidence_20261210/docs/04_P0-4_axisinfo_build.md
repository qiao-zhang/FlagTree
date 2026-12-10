# 04 P0-4：AxisInfo 的构建条件

源码：`runOnOperation()` 中 `axisInfoAnalysis.emplace(m)` 的条件。

## 1. 现象

这是一个“配置组合”问题，不是单个算子的性能曲线：

- RLC 的 access-safety guard（P0-1b、P0-3、store 侧）都依赖
  `ModuleAxisInfoAnalysis` 提供的真实 contiguity；
- 但原代码只在 `smallComponentSolving` 为真时才构建 AxisInfo。

因此，如果只打开 `costBased` / access-safety，而不打开 small-component，
`axisInfo` 为 `nullptr`，所有真实地址查询都会退化成“未知/1”。

## 2. 分析

原代码：

```cpp
std::optional<ModuleAxisInfoAnalysis> axisInfoAnalysis;
if (smallComponentSolving)
  axisInfoAnalysis.emplace(m);
ModuleAxisInfoAnalysis *axisInfo =
    axisInfoAnalysis ? &*axisInfoAnalysis : nullptr;
```

而 `widensPastRealContiguity(axisInfo, ...)` 在 `axisInfo == nullptr` 时
会保守地认为 `realContig == 1`。结果：

- 打开 store 扩宽/access-safety 时，所有 store widening 都被拒绝，
  看起来像“优化没生效”；
- 反过来，如果某个 guard 在 null 时选择了放行，又会变成不安全。

这不是某个算子的回退，而是**消融/开关组合不可信**：你以为打开了
access-safety，实际上它拿到的是空分析。

## 3. 验证

- 代码级：`verification/pass_results_after_p0.txt` 的
  `store_on` / `store_off` 列来自同一套 pass 选项，`store_diff=0`，
  说明 store-remat 子开关本身没有额外行为差异。
- `repro/static_audit_results.txt` 记录了源码条件（`smallComponentSolving`
  单条件 → `costBased || smallComponentSolving`）。
- 该项没有单独的端到端时间收益；它保证后续 P0/P1/P2 的 A/B 是在
  “AxisInfo 真的可用”的前提下测的。

## 4. 改动

```cpp
// The access-safety guards also depend on AxisInfo. Build it whenever any
// RLC phase that consults real contiguity is enabled, not only for the
// small-component phase; otherwise opening access-safety alone would see
// realContig == 1 and reject every store widening.
if (costBased || smallComponentSolving)
  axisInfoAnalysis.emplace(m);
```

## 5. 结果

- 只要打开 `costBased` 或 `smallComponentSolving`，`axisInfo` 都可用；
- access-safety 的判定与消融标签一致；
- 对最终三个算子（sort/QR/any_dims）没有直接的性能数字，但它是
  P0-1b/P0-3 能正确工作的前提。

## 6. 进一步空间

- AxisInfo 是 module 级分析，构建有成本。后续可以按需构建（lazy），
  或者只对真正被 guard 查询的函数构建。
- 建议把“哪些 phase 需要 AxisInfo”做成显式依赖表，避免再出现
  “开关打开但分析为空”的组合。
