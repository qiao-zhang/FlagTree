# 01 P0-1：scatter / decoalesce guard 无条件化

源码：`solveSmallComponents()` 的 `commitIfProfitable` 分支。

## 1. 现象

`perf_sort` int32 正确 record 复跑（P0 之前，1 轮）：

| shape | A (RLC off) | B (RLC on) | gap |
| --- | ---: | ---: | ---: |
| [64,64] | 0.175773 | 5.14851 | **-96.6%** |
| [256,256] | 0.285614 | 8.42307 | **-96.6%** |
| [1024,1024] | 1.11853 | 32.8366 | **-96.6%** |

IR 上，B 把 `sweep` 写回的 4 个 convert 全部删掉，并把写回布局从
`#blocked1`（`sizePerThread=[1]`）改成 `#blocked`（`spt=[4]`）：

```text
# A: ir/sort_sweep.a.ttgir
#blocked  = spt=[4] threads=[32] warps=[4] order=[0]
#blocked1 = spt=[1] threads=[32] warps=[4] order=[0]
%2 = convert_layout %arr_10 : 2048xi32 #blocked -> #blocked1
%5 = convert_layout %associate_arr_15 : 2048xi64 #blocked -> #blocked1
tt.store %9, %2, %10 : tensor<2048x!tt.ptr<i32>, #blocked1>
tt.store %11, %5, %10 : tensor<2048x!tt.ptr<i64>, #blocked1>

# B: ir/sort_sweep.b.ttgir
# 只剩 #blocked（spt=[4]），两个 convert 消失
tt.store %6, %arr_10, %matches_21 : tensor<2048x!tt.ptr<i32>, #blocked>
tt.store %7, %associate_arr_15, %matches_21 : tensor<2048x!tt.ptr<i64>, #blocked>
```

`sweep` 的写地址来自前缀和（`pos`），是**数据相关 scatter**，不是连续写。
`spt=[4]` 只是逻辑上每线程 4 个元素，真实地址不能保证连续；删掉 convert 后
写回变成未合并 scatter，实测慢约 29 倍。

## 2. 分析

`commitIfProfitable` 里原来的门是“弱 proposal 才检查”：

```cpp
bool isWeakProposal =
    removedConverts < 2 && !proposalHasLoopResidentValue(proposal);
if (isWeakProposal &&
    (restrictWeakStoreProposals || proposalAmplifiesScatterStore(proposal)))
  return false;
...
if (removedConverts < 2 && proposalDecoalescesContiguousStore(proposal))
  return false;
```

sort 的 proposal 恰好删了 **4 个** convert，而且位于 loop 内，所以
`isWeakProposal == false`，两个 scatter/coalesce 保护都被绕过。

`repro/ablation_results.md` 的 pass 级消融确认了来源：

```text
cost=1 backward=0 small=0 store=0 => conv=5
cost=1 backward=0 small=1 store=0 => conv=0   <-- 与 B 一致
```

即 4→0 是 **small-component solving** 做的，不是 store-remat。

## 3. 验证

- `verification/pass_results_after_p0.txt`：
  `sort_sweep: input=4 all_off=5 small_on=5`（P0 前 small_on=0）。
- `repro/test_evidence.py` 断言：
  `[PASS] sort non-identity: input 4 -> all-off 5`、
  `[PASS] sort small-component keeps writeback convert: 5`。
- 真实复跑里，1024×1024 的 A/B `sweep` TTGIR 在 P0 后 `diff -rq` 为空
  （`verification/single_op_replay_after_p0.md`）。

## 4. 改动

把访存安全从“弱 proposal 才查”改为“所有 proposal 都查”：

```cpp
if (proposalAmplifiesScatterStore(proposal))
  return false;
if (proposalDecoalescesContiguousStore(proposal))
  return false;
if (proposalWidensLoadAccess(proposal))
  return false;
```

并删除原来的 `isWeakProposal` 条件和 `removedConverts < 2` 的 store 分支。

## 5. 结果

- `sweep` 写回恢复为 `#blocked1`，A/B sweep IR 一致；pass 级 `small_on=5`。
- **但 sort 整体仍是 -96.6%**：剩余瓶颈在
  `compute_global_hist_kernel`，不是 sweep。这是 P1 的工作（见 07）。
- 结论：P0-1 是必要修复，单独不足以保证 sort 时间回正。

## 6. 进一步空间

- 当前判断 scatter 仍依赖 `proposalAmplifiesScatterStore` 的启发式；
  后续应统一成 `AccessShape`（affine / data-dependent / realContig /
  currentWidth / targetWidth），让 store、atomic、gather 共用同一套判定。
- 对确认安全的连续写回，仍可尝试删 convert；需要 SASS/hgbin 或
  `realContig` 证明，而不是只看 layout 宽度。
