# touka-engine

面向传统独立 RAM/VRAM PC 的跨平台大模型异构推理引擎。纯 **C23**（Clang 23 硬锁），
原生零转换加载 LookAtMyQuant（LAMQ）切分/打包模型；**Vulkan Compute 为默认底座**，
检测到 NVIDIA 驱动时仅 Tensor 加速部分动态切换为 CUDA 插件（主二进制零编译期 CUDA 依赖）。

## 硬性指标（charter 摘要）

| 指标 | 目标 |
|---|---|
| 上下文 | 8 GB（RX 6650 XT）与 16 GB（Tesla T4）VRAM 下稳定 ≥ 128K tokens |
| 零 Swap | 运行期系统 Swap 增量严格为 0（Hard RAM Watermark：预留 max(2.5 GiB, 20%)） |
| 吞吐 | T4 128K Decode ≥ 45 tok/s；6650 XT Decode ≥ 30–50 tok/s，Prefill ≥ 250 tok/s |
| 可移植 | 同一套 C23 源码 Linux x86_64 + Windows x86_64 编译通过，零警告 |

## 构建（Clang 23 硬锁）

```bash
# Linux（Debian/Ubuntu，apt.llvm.org）
wget -qO- https://apt.llvm.org/llvm.sh | sudo bash -s -- 23
cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-23 -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 工具示例
./build/touka version
./build/tools/touka-gen-fake-model /tmp/fake-model
./build/touka verify /tmp/fake-model
```

Windows：从 [LLVM 23.1.0 release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.0)
取 `clang+llvm-23.1.0-x86_64-pc-windows-msvc.tar.xz` 解压后加入 PATH（CI 即此流程）。
严禁 MSVC `cl.exe`（C23 支持不完整）。

## 工程状态（plan v1.1，6 周节奏）

| Phase | 内容 | 状态 |
|---|---|---|
| 1 | C23 底座、PAL、lamq-loader、CPU 后端（REFERENCE/NATIVE）、tokenizer、格式规范 DRAFT、CI | ✅ 底座完成；W2 算子 oracle 4/5 落地（l18 待真实格式）+ 全链路冒烟 |
| 2 | CUDA Tensor 动态插件（sm_75 IMMA/dp4a/K8V4），Colab T4 实测 | ✅ fp16 HMMA GEMM **117.9 GFLOP/s**（2.4× fp32），int8 IMMA GEMM 三组 bit-exact，int8 DP4A GEMV **68.3 µs / 245.7 GB/s**（vs fp32 796.5 µs，~11.6×，bit-exact），单 pass 在线 softmax attn **909 µs / 938 µs**（vs 3-pass 553 ms / 2.21 s，~600–2360×；含 split-K + 3-head 共享 K/V），VK 同构 shader lavapipe **23.6 ms / 98.3 ms**，MoE 并行 expert dispatch **52.6 ms → 2.18 ms**（~24×），fused QKV **111–126 µs**（vs 三 launch 317–369 µs，~2.9×，bit-exact），128K 分页 attention **10.9 ms / 98.4 GB/s**（vs 串行 1.65 s，~150×）；全算子 **T4 ALL GREEN**（CUDA 5/5 + VK 5/5）|
| 3 | Vulkan 后端（4 × SPIR-V，#embed 内嵌）、防 Swap pager、kslot 调度 | 🚧 骨架 + 传输链路（真实 iGPU 验证）、SPIR-V gemv（A3 PASS 6.7e-06）、批量流模型、水位线执行器 + kslot pager 完成；gemm/attn/moe GLSL 待落地 |
| 4 | DSpark、OpenAI 兼容 serve（零依赖 HTTP/1.1+SSE）、CLI 完整化 | ⏳ |

CI：GitHub Actions 双平台（ubuntu-24.04 clang-23 / windows-2025 clang-23.1.0），
`-O3 -Wall -Wextra -Werror`（`TOUKA_WERROR=ON`）+ ctest 全绿为准入。

## 测试与一致性阶梯（plan v1.1 D2）

| 层级 | 内容 | 状态 |
|---|---|---|
| 单元 | json / loader（含路径穿越、sha256 负例）/ tokenizer / sha256（NIST 向量）/ cpu backend / smoke | ✅ 10 套件 |
| A1 op 级 | REFERENCE oracle（gemv、gemm、GQA-3 attn、fused MoE）vs NATIVE/量化后端 | ✅ oracle 就位，NATIVE 待 AVX2 |
| A2 模型级 | 全链路 mini-forward golden 快照（loader → gemv → attn → MoE） | ✅ |
| A3 后端级 | cuda/vk vs cpu-native（T4/6650 XT 实测） | ✅ T4 全绿：CUDA 5 算子 + VK 5 算子；fp32 gemv `max_abs_diff=6.7e-06`，int8 DP4A gemv `mismatch=0`（2026-12-03，`colab run --gpu T4 --session touka-t4 --timeout 900 colab/t4_validate.py`） |

## 目录结构

```
include/touka/    公共头（tensor_ops.h = 冻结的 Tensor ABI v1 契约）
src/pal/          平台抽象（pal_posix.c / pal_win32.c）
src/loader/       JSON 扫描器 + LAMQ 仓库加载器 + tokenizer
src/util/         log / metrics / budget（防 Swap 水位线）
src/backends/cpu/ CPU 后端（ABI 参考实现 + REFERENCE 精度 oracle）
src/app/          touka CLI
src/testutil/     假模型生成 / 临时目录（测试基建）
tools/            touka-gen-fake-model
tests/            ctest 单测（json / loader / tokenizer / cpu backend / smoke）
docs/             model-format.md（DRAFT 规范）、attention.md（attention 实现状态）、bench.md（算子基准汇总）
```

## 关键设计决策（plan v1.1）

- **D1** Clang 硬锁 23（CMake 检测 < 23 直接 fail）。
- **D2** 无官方模型仓库期间：自持 DRAFT 格式规范 + 合成模型 known-answer 测试 +
  分层一致性阶梯（A1 op 级 / A2 模型级 / A3 后端级），真实仓库到位后跑 `verify` 差异清单。
- **D3** HTTP/SSE 零依赖手写。
- **D4** Tensor 虚表 ABI 在 Phase 1 冻结（含 pinned 内存、vram_query、get_caps、
  错误传播、abi_version/struct_size 校验），CPU 后端为第一个完整实现者。

## 许可证

AGPL-3.0-or-later（GNU Affero 通用公共许可证 v3 或更高版本），全文见
[LICENSE](LICENSE)。
