# 08 P2：把 duplicable-load remat 限定到 MMA 函数

源码：`backwardRematerialization()` + 新增 `functionHasMmaEncoding(FuncOp)`。

完整逐 pass 证据见 `implementation/P2_ROOT_CAUSE.md`，这里按五段式压缩。

## 1. 现象

`any_dims` [100,256,100] bf16、dims [0,1] 正确 record 复跑：

```text
A 0.014953 ms
B 0.047574 ms
gap -68.6%
```

IR：

```text
A: #blocked [32,1] order [0,1]，2 个 convert（最后的 atomic）
B: #blocked [1,32] order [1,0]，4~5 个 convert，shared 1024 -> 8192
```

B 里 `vals` 的 load、reduce、地址链全部翻到 `[1,32]`，并且多出指针
round-trip：

```text
%input_offsets_55 = convert_layout ... [32,1] -> [1,32]
%vals_77 = addptr ... [1,32]
%vals_78 = convert_layout %vals_77 : [1,32] -> [32,1]
%vals_79 = tt.load %vals_78 ... [32,1]
```

## 2. 分析

RLC 在 `make_ttgir` 里运行 **3 次**，第 1 次和第 2 次之间夹着
`TleSelectEncodings`。用 `MLIR_ENABLE_DUMP=1` 重编译录制的 TTIR，得到：

```text
RLC#1 输出: converts=4, load [32,1], reduce [32,1]   <- load 还对
TleSelectEncodings: 把 load 翻到 [1,32]              <- 被地址链副本带偏
RLC#2 输出: converts=5, load [1,32], reduce [1,32]
RLC#3 输出: converts=5, load [1,32], reduce [1,32]
```

也就是说 RLC#1 自己没有翻 load，但它把 `vals` 的**地址/mask 链复制**成了
`[1,32]`；`TleSelectEncodings` 看到这条副本后，把整个 kernel 翻过去。

根因是增强路径无条件启用 **duplicable-load rematerialization**。它的文档
用途是“把一个小向量 load 复制到 MMA accumulator 的 row broadcast 上”，
但 any_dims 没有 MMA，复制只留下地址链副本和指针 convert。

消融证据（在录制的 pre-RLC1 IR 上只跑 RLC pass）：

| 配置 | converts |
| --- | ---: |
| `--enable 0`（baseline） | 2 |
| `--enable 1`，四个子 phase 全关 | 4 |
| `--enable 1`，全开 | 4 |
| `--enable 1`，`duplicableLoadRemat=false` | **2** |

四个子 phase 全关仍复现，说明不是 cost/backward/small/store，而是
master 开关下的 dup-load。

## 3. 验证

- 逐 pass IR dump（`P2_ROOT_CAUSE.md` 的表格）。
- `run_rlc_pass.py` 单 pass 消融（上表）。
- 全局 `duplicableLoadRemat=false` 实验：load/reduce 三次调用都保持 `[32,1]`。
- pass fixture：`any_dims small_on=0`、sort 5、QR 5、polar 2、batch_norm 0。
- 真实复跑见第 5 节。

## 4. 改动

新增：

```cpp
static bool functionHasMmaEncoding(FuncOp funcOp) {
  // 扫描 result type 是否含 MmaEncodingTrait 或 MMA slice
}
```

在 `backwardRematerialization` 的逐函数循环里：

```cpp
bool funcDupLoads = duplicableLoadRemat && functionHasMmaEncoding(funcOp);
LayoutRematerialization layoutRemat(funcOp, funcDupLoads,
                                   funcDupLoads ? axisInfo : nullptr,
                                   /*storeLayoutRemat=*/false,
                                   replicationCost);
```

非 MMA 函数（any_dims）走与关闭 dup-load 完全相同的路径；MMA kernel
保留该优化。

被证伪并删除的 4 个尝试见 09。

## 5. 结果

| op | 修复前 | 修复后 |
| --- | ---: | ---: |
| any_dims [100,256,100] | -68.6% | **+0.05%** |
| perf_sort 64/256/1024 | ~-96.6% | +4.06% / +11.81% / +11.83% |
| linalg_qr reduced/complete/r | ~-50% | +9.48% / +9.42% / +8.07% |

any_dims 修复后 TTGIR：

```text
A: 2 converts，[32,1] + 1D [32]
B: 0 converts，只有 [32,1]
```

即 B 反而比 A 更干净：atomic 也直接用 `slice<dim=1, parent=#blocked>`，
不需要转成 1D。

## 6. 进一步空间

- **管道稳定性**：RLC 与 `TleSelectEncodings` 的交互很脆弱。建议在
  pipeline 层加一个“RLC 输出地址链不重复”的 invariant，或者把 TLE
  select-encodings 移到 RLC 之前/之后固定位置。
- **显式子开关**：为 duplicable-load 增加
  `enable-rlc-enhance-duplicable-load-remat`，便于单独消融。
- **地址链去重**：即使允许 dup-load，也应避免“复制地址链但 load 不复制”
  的半套复制；可以在复制前要求 load 本身也能跟到目标 encoding。
- any_dims 已基本持平，进一步收益主要来自访存向量化/掩码消除，ROI 较低。
