# 最终 build（bmm + mm guard）与来源

最终 6 轮 Tier0 使用的已安装二进制来源，用于复现和防止“混入未提交改动”的疑问。

## 代码

```text
repo    https://github.com/qiao-zhang/FlagTree.git
branch  rlc_enhance_ppu_v2
commit  bd1fd75bb  fix(ppu): keep one-shot matmul store converts in small-component solving
parent  677e07f6a  fix(ppu): keep one-shot coalesced store converts from address-chain duplication
file    third_party/ppu/spec_cpp/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
git diff --check        clean
git status --porcelain  clean（third_party/ppu/spec_cpp）
```

## wheel / 二进制

构建时 mm 改动尚未提交，因此 wheel 版本字符串仍是
`flagtree-0.7.0+ppu.git677e07f6`（= 父提交），但工作树包含 mm guard；
`bd1fd75bb` 的 diff 与 `implementation/mm_guard_candidate.patch` 完全一致
（已用 `diff` 校验），所以从 `bd1fd75bb` 重建等价。

```text
wheel   /tmp/opencode/mmwheels2/flagtree-0.7.0+ppu.git677e07f6-cp312-cp312-linux_x86_64.whl
sha256  7298ff129f0fe3b125ceed85faff772c00b3155d1ba4f62d9e425731910b4b46

installed /usr/local/lib/python3.12/site-packages/triton
triton    3.6.0
libtriton.so sha256 f32295592ef30ed6eeb40dbc18610d037919a2c6d817681559f1f76d5bd9eaaa
（与构建目录 /tmp/opencode/mmpkg2/triton/_C/libtriton.so 一致）
ppu module True
```

## 安装后行为验证

用已安装的 triton 从 A 侧 TTIR 重编译 `mm 16x1024x1024x1024`：

```text
mm_kernel_general.ttir: converts=1
tt.store %C_138, %0, %mask_144 : tensor<64x64x!tt.ptr<f32>, #blocked1>
```

即 mm guard 生效（P2 无 guard 时 B 侧 conv=0）。

pass fixtures 8/8、`repro/test_evidence.py` 5/5 在安装该 wheel 后通过。
