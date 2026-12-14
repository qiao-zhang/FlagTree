# gated 复测 vs full_1201/ab 详细对比

## 口径

| 项 | full_1201/ab | gated 复测（2026-12-10） |
| --- | --- | --- |
| build | `65e1fc156`（+dirty，P0/P1/P2 之前） | `478fde9ad`（P0/P1/P2 + bmm/mm guard + gate 修复） |
| record | `runs/ppu/all_1104`（少了 `/base`） | `runs/ppu/all_1104/base` |
| 测量 | 全部 `replay_fallback`（两侧现场 autotune） | 正确 record，6 轮，无 replay |
| 用途 | 发现早期回退的面 | 当前 build 的真实结论 |

> 因此本表是“早期全量扫描 vs 当前定点复测”的对照，不是同一口径的 A/B。gap = median(A)/median(B)-1，正数表示 RLC-on 更快。

## 汇总

| 算子 | 对比行数 | full F/S/same | full gap 范围 | gated F/S/same | gated gap 范围 |
| --- | ---: | --- | --- | --- | --- |
| `main:mm@mm` | 20 | 0/0/20 | 全部 same | 0/0/20 | 全部 same |
| `main:bmm@bmm` | 10 | 0/0/10 | 全部 same | 0/0/10 | 全部 same |
| `main:perf_sort@sort` | 3 | 0/3/0 | -96.6% ~ -96.6% | 3/0/0 | +4.0% ~ +11.8% |
| `main:linalg_qr@linalg_qr` | 3 | 0/3/0 | -50.2% ~ -46.5% | 3/0/0 | +8.3% ~ +9.5% |
| `main:any_dims@any` | 1 | 0/1/0 | -75.5% ~ -75.5% | 0/0/1 | 全部 same |
| `vllm:perf_router_gemm@blas_perf_parallel` | 10 | 7/0/2 | +1.6% ~ +42.5% | 7/0/2 | +1.3% ~ +42.7% |
| `vllm:indexer_k_quant_and_cache_benchmark@indexer_k_quant_and_cache` | 21 | 0/0/21 | 全部 same | 11/0/9 | +1.0% ~ +6.0% |
| `vllm:moe_sum@moe_sum` | 2 | 0/0/2 | 全部 same | 0/0/2 | 全部 same |

### mm（慢行 20 行）

`main:mm@mm`；对比行数 20/20。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | [[1, 4096], [4096, 128256]] | same | -0.15% | same | -0.04% | +0.11pt | full 为 replay |
| bfloat16 | [[2, 3584], [3584, 3584]] | same | -0.09% | same | +0.02% | +0.11pt | full 为 replay |
| bfloat16 | [[4, 3584], [3584, 3584]] | same | -0.04% | same | -0.02% | +0.02pt | full 为 replay |
| bfloat16 | [[1, 3584], [3584, 152064]] | same | -0.02% | same | -0.04% | -0.03pt | full 为 replay |
| bfloat16 | [[1, 3584], [3584, 37888]] | same | -0.00% | same | -0.01% | -0.01pt | full 为 replay |
| bfloat16 | [[1, 4096], [4096, 28672]] | same | +0.00% | same | -0.00% | -0.01pt | full 为 replay |
| bfloat16 | [[8, 3584], [3584, 3584]] | same | +0.01% | same | -0.06% | -0.07pt | full 为 replay |
| bfloat16 | [[1, 4096], [4096, 14336]] | same | +0.02% | same | -0.02% | -0.04pt | full 为 replay |
| bfloat16 | [[3, 3584], [3584, 3584]] | same | +0.04% | same | -0.05% | -0.09pt | full 为 replay |
| bfloat16 | [[1, 3584], [3584, 18944]] | same | +0.06% | same | +0.01% | -0.05pt | full 为 replay |
| float32 | [[1, 4096], [4096, 128256]] | same | -0.01% | same | +0.00% | +0.01pt | full 为 replay |
| float32 | [[1, 4096], [4096, 14336]] | same | -0.01% | same | +0.00% | +0.01pt | full 为 replay |
| float32 | [[1, 4096], [4096, 28672]] | same | -0.01% | same | -0.01% | -0.00pt | full 为 replay |
| float32 | [[1, 3584], [3584, 152064]] | same | +0.00% | same | +0.02% | +0.02pt | full 为 replay |
| float32 | [[1, 3584], [3584, 37888]] | same | +0.00% | same | +0.01% | +0.01pt | full 为 replay |
| float32 | [[1, 3584], [3584, 18944]] | same | +0.01% | same | -0.01% | -0.01pt | full 为 replay |
| float32 | [[2, 3584], [3584, 3584]] | same | +0.02% | same | +0.02% | -0.01pt | full 为 replay |
| float32 | [[4, 3584], [3584, 3584]] | same | +0.06% | same | -0.03% | -0.09pt | full 为 replay |
| float32 | [[3, 3584], [3584, 3584]] | same | +0.07% | same | -0.00% | -0.07pt | full 为 replay |
| float32 | [[8, 3584], [3584, 3584]] | same | +0.08% | same | -0.00% | -0.08pt | full 为 replay |

### bmm（5 shape × 2 dtype）

`main:bmm@bmm`；对比行数 10/10。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | [[4, 98, 4096], [4, 4096, 6144]] | same | -0.01% | same | +0.00% | +0.01pt | full 为 replay |
| bfloat16 | [[4, 98, 4096], [4, 4096, 1024]] | same | -0.00% | same | +0.00% | +0.01pt | full 为 replay |
| bfloat16 | [[4, 98, 3584], [4, 3584, 512]] | same | +0.00% | same | +0.04% | +0.04pt | full 为 replay |
| bfloat16 | [[4, 98, 3584], [4, 3584, 4608]] | same | +0.00% | same | +0.01% | +0.01pt | full 为 replay |
| bfloat16 | [[4, 256, 3584], [4, 3584, 512]] | same | +0.01% | same | -0.02% | -0.03pt | full 为 replay |
| float32 | [[4, 98, 4096], [4, 4096, 1024]] | same | -0.18% | same | +0.18% | +0.37pt | full 为 replay |
| float32 | [[4, 256, 3584], [4, 3584, 512]] | same | -0.00% | same | -0.01% | -0.01pt | full 为 replay |
| float32 | [[4, 98, 3584], [4, 3584, 4608]] | same | +0.00% | same | -0.05% | -0.06pt | full 为 replay |
| float32 | [[4, 98, 3584], [4, 3584, 512]] | same | +0.01% | same | +0.01% | +0.00pt | full 为 replay |
| float32 | [[4, 98, 4096], [4, 4096, 6144]] | same | +0.02% | same | +0.00% | -0.02pt | full 为 replay |

### perf_sort

`main:perf_sort@sort`；对比行数 3/3。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| int32 | ([[256, 256]], {'dim': -1, 'descending': False}) | slower | -96.60% | faster | +11.79% | +108.39pt | slower→faster |
| int32 | ([[64, 64]], {'dim': -1, 'descending': False}) | slower | -96.56% | faster | +4.03% | +100.59pt | slower→faster |
| int32 | ([[1024, 1024]], {'dim': -1, 'descending': False}) | slower | -96.56% | faster | +11.84% | +108.40pt | slower→faster |

### linalg_qr

`main:linalg_qr@linalg_qr`；对比行数 3/3。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 | ([[1024, 1024]], {'mode': 'r'}) | slower | -50.17% | faster | +8.32% | +58.49pt | slower→faster |
| float32 | ([[1024, 1024]], {'mode': 'complete'}) | slower | -46.57% | faster | +9.42% | +55.99pt | slower→faster |
| float32 | ([[1024, 1024]], {'mode': 'reduced'}) | slower | -46.54% | faster | +9.45% | +55.99pt | slower→faster |

### any_dims

`main:any_dims@any`；对比行数 1/1。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | ([[100, 256, 100]], {'dim': [0, 1]}) | slower | -75.48% | same | +0.06% | +75.54pt | slower→same |

### perf_router_gemm

`vllm:perf_router_gemm@blas_perf_parallel`；对比行数 10/10。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | [[1, 4096], [8, 4096]] | undecided | -0.76% | undecided | -1.46% | -0.69pt | full 为 replay |
| bfloat16 | [[4096, 7168], [128, 7168]] | same | -0.00% | same | -0.09% | -0.09pt | full 为 replay |
| bfloat16 | [[4096, 4096], [8, 4096]] | same | +0.01% | same | +0.03% | +0.02pt | full 为 replay |
| bfloat16 | [[64, 7168], [64, 7168]] | faster | +1.63% | faster | +1.33% | -0.30pt | full 为 replay |
| bfloat16 | [[1024, 7168], [128, 7168]] | faster | +1.77% | faster | +1.69% | -0.08pt | full 为 replay |
| bfloat16 | [[256, 7168], [64, 7168]] | faster | +2.22% | faster | +2.34% | +0.12pt | full 为 replay |
| bfloat16 | [[16, 4096], [8, 4096]] | faster | +9.80% | faster | +9.06% | -0.74pt | full 为 replay |
| bfloat16 | [[64, 4096], [8, 4096]] | faster | +29.84% | faster | +32.60% | +2.76pt | full 为 replay |
| bfloat16 | [[256, 4096], [8, 4096]] | faster | +37.45% | faster | +37.54% | +0.09pt | full 为 replay |
| bfloat16 | [[1024, 4096], [8, 4096]] | faster | +42.53% | faster | +42.71% | +0.18pt | full 为 replay |

### indexer_k_quant_and_cache

`vllm:indexer_k_quant_and_cache_benchmark@indexer_k_quant_and_cache`；对比行数 21/21。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | ([[2048, 512], [256, 16, 528], [2048], 128], {'scale_fmt': 'ue8m… | same | -0.51% | same | +0.04% | +0.55pt | full 为 replay |
| bfloat16 | ([[16, 512], [2, 16, 528], [16], 128], {'scale_fmt': 'ue8m0'}) | same | -0.49% | undecided | +1.40% | +1.89pt | same→undecided |
| bfloat16 | ([[256, 512], [32, 16, 528], [256], 128], {'scale_fmt': 'ue8m0'}… | same | -0.14% | faster | +5.51% | +5.66pt | same→faster |
| bfloat16 | ([[8, 512], [1, 16, 528], [8], 128], {'scale_fmt': 'ue8m0'}) | same | -0.12% | faster | +3.43% | +3.55pt | same→faster |
| bfloat16 | ([[65536, 512], [2048, 64, 528], [65536], 128], {'scale_fmt': 'u… | same | -0.12% | faster | +5.77% | +5.89pt | same→faster |
| bfloat16 | ([[128, 512], [16, 16, 528], [128], 128], {'scale_fmt': 'ue8m0'}… | same | -0.08% | same | +0.19% | +0.27pt | full 为 replay |
| bfloat16 | ([[17, 512], [3, 16, 528], [17], 128], {'scale_fmt': 'ue8m0'}) | same | -0.06% | faster | +2.12% | +2.18pt | same→faster |
| bfloat16 | ([[8192, 512], [256, 64, 528], [8192], 128], {'scale_fmt': 'ue8m… | same | -0.01% | same | +0.41% | +0.42pt | full 为 replay |
| bfloat16 | ([[32768, 512], [1024, 64, 528], [32768], 128], {'scale_fmt': 'u… | same | -0.01% | faster | +1.16% | +1.17pt | same→faster |
| bfloat16 | ([[65536, 512], [8192, 16, 528], [65536], 128], {'scale_fmt': 'u… | same | -0.01% | faster | +5.77% | +5.78pt | same→faster |
| bfloat16 | ([[1, 512], [1, 16, 528], [1], 128], {'scale_fmt': 'ue8m0'}) | same | +0.00% | faster | +6.01% | +6.01pt | same→faster |
| bfloat16 | ([[32, 512], [4, 16, 528], [32], 128], {'scale_fmt': 'ue8m0'}) | same | +0.00% | same | +0.04% | +0.04pt | full 为 replay |
| bfloat16 | ([[512, 512], [64, 16, 528], [512], 128], {'scale_fmt': 'ue8m0'}… | same | +0.00% | same | +0.19% | +0.19pt | full 为 replay |
| bfloat16 | ([[16384, 512], [2048, 16, 528], [16384], 128], {'scale_fmt': 'u… | same | +0.00% | faster | +1.01% | +1.01pt | same→faster |
| bfloat16 | ([[32768, 512], [4096, 16, 528], [32768], 128], {'scale_fmt': 'u… | same | +0.00% | faster | +1.18% | +1.18pt | same→faster |
| bfloat16 | ([[8192, 512], [1024, 16, 528], [8192], 128], {'scale_fmt': 'ue8… | same | +0.01% | same | +0.28% | +0.27pt | full 为 replay |
| bfloat16 | ([[64, 512], [8, 16, 528], [64], 128], {'scale_fmt': 'ue8m0'}) | same | +0.02% | same | -0.19% | -0.21pt | full 为 replay |
| bfloat16 | ([[2, 512], [1, 16, 528], [2], 128], {'scale_fmt': 'ue8m0'}) | same | +0.02% | faster | +2.46% | +2.44pt | same→faster |
| bfloat16 | ([[4, 512], [1, 16, 528], [4], 128], {'scale_fmt': 'ue8m0'}) | same | +0.04% | faster | +2.02% | +1.98pt | same→faster |
| bfloat16 | ([[1024, 512], [128, 16, 528], [1024], 128], {'scale_fmt': 'ue8m… | same | +0.12% | same | -0.05% | -0.17pt | full 为 replay |
| bfloat16 | ([[4096, 512], [512, 16, 528], [4096], 128], {'scale_fmt': 'ue8m… | same | +0.56% | same | +0.02% | -0.55pt | full 为 replay |

### moe_sum（基线 sanity）

`vllm:moe_sum@moe_sum`；对比行数 2/2。

| dtype | shape | full_1201 verdict | full gap | gated verdict | gated gap | Δ(gated-full) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | [[10000, 1, 65536], [10000, 65536]] | same | -0.05% | same | -0.01% | +0.05pt | full 为 replay |
| float16 | [[10000, 1, 65536], [10000, 65536]] | same | +0.04% | same | -0.01% | -0.04pt | full 为 replay |

## 结论

- `perf_sort` / `linalg_qr` / `any_dims`：full_1201 里是 -96.6% / -50% / -75.5% 的回退，gated 后分别变为 +4.0~+11.8% / +8.3~+9.5% / same（回退消除）。
- `perf_router_gemm`：两次一致，7 faster / 0 slower，最高 +42.7%。
- `indexer_k_quant_and_cache`：full_1201 全部 same；gated 后 11 faster / 9 same / 1 undec，最高 +6.0%。
- `mm` 20 行与 `bmm` 10 行：full_1201 与 gated 都是 same。这两个回退不在
  full_1201（build `65e1fc156`）上出现，而是在 P2 build（`9b1cb348f`）的
  47-op Tier0 上出现（mm 27 行、bmm 5/5 slower）；gated 的作用是把它拉回 same，
  不是加速。build 顺序：
  `65e1fc156` → `9b1cb348f`(P2) → `677e07f6a`(bmm) → `bd1fd75bb`(mm) → `478fde9ad`(gate)。
- `moe_sum [10000,1,65536]`：full_1201 为 same；bug build 曾 A 61.74ms/B 1.25ms（+4840%），gate 修复后回到 A 1.2485ms / B 1.2489ms（same）。

原始数据：`/tmp/opencode/gated_*/rows.csv`、`runs/ppu/full_1201/ab/rows.csv`。
