# 05 P0-5：`storeLayoutRemat` 与 `duplicableLoadRemat` 解耦

源码：`runOnOperation()` 里的 `backwardRematerialization(...)` 调用。

## 1. 现象

消融实验出现“标签和实际开关不一致”：

- 命令行给 `enable_rlc_enhance_store_layout_remat=0`；
- 但 `backwardRematerialization` 的**第一个参数** `duplicableLoadRemat`
  也被传成了 `storeLayoutRemat`；
- 于是 `--store-remat=0` 同时关掉了 store writeback remat 和
  duplicable-load remat。

`repro/ablation_results.md` 不得不加注：

> `--store-remat` is wired to `enable_rlc_enhance_store_layout_remat`, but
> `backwardRematerialization(m, storeLayoutRemat, ...)` also uses it as
> `duplicableLoadRemat`. The label should be read as **store+dupLoad**, not
> store-only.

## 2. 分析

原代码：

```cpp
changed = backwardRematerialization(
    m, /*duplicableLoadRemat=*/storeLayoutRemat, enableRlcEnhance);
```

`storeLayoutRemat = enableRlcEnhance && enableRlcEnhanceStoreLayoutRematerialization`。
所以只要用户关掉 store-remat，dup-load 也一起关掉。

这会带来两个后果：

1. **消融结论不可信**：你无法判断某个收益/回退是 store-remat 还是
   dup-load 造成的；
2. **掩盖真正的回退源**：P2 的 any_dims 回退正是 dup-load 导致的，
   但在旧标签下会被误归因到 store-remat。

## 3. 验证

- `repro/ablation_results.md` 的 caveat 直接记录了这个绑定。
- 解耦后，`duplicableLoadRemat` 只跟 master `enableRlcEnhance` 走；
  P2 再把它限定到 MMA 函数（见 08）。
- `verification/pass_results_after_p2_final.txt` 中
  `store_on=store_off`、`store_diff=0`，说明 store-remat 子开关已独立。

## 4. 改动

```cpp
// Keep duplicable-load remat independent of the store-remat sub-switch.
// Previously --store-remat=0 also disabled duplicable loads, which made
// the ablation label wrong and removed a potential win.
changed = backwardRematerialization(
    m, /*duplicableLoadRemat=*/enableRlcEnhance, enableRlcEnhance);
```

## 5. 结果

- 消融标签恢复语义：`store-remat` 只控制 store writeback remat。
- dup-load 仍然跟随 master 开关；它的安全性由 P2 的 MMA scope 保证。
- 没有单独的端到端时间数字；它的价值是让后续 P1/P2 的归因成立。

## 6. 进一步空间

- P0 只做了 C++ 调用层解耦，还没有独立的 CLI 子开关。
  `DEVELOPMENT_PLAN.md` §11.6 建议新增
  `enable-rlc-enhance-duplicable-load-remat`，这样可以在不关 master 的
  情况下单独做消融。
- 建议在 `pass_results` 里增加一列 `dup_load_on/off`，把两个维度都记录下来。
