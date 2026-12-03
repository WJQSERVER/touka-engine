# RDNA2 (RX 6600/6650 XT) — Vulkan 能力基线与派发表（2026-12）

> 本文档记录 RX 6650 XT（RDNA2, Navi23, gfx1031）在 **Adrenalin (Windows)** 与
> **Mesa RADV (Linux)** 下可用的 Vulkan 计算能力、driver 支持状态，以及 touka-engine
> 的派发决策。除特别标注，均未在真机验证（旗舰机型到货/接入后跑 `touka bench` 对拍）。
> T4 数据不在本文档范围。

## 1. 已确认可用（Adrenalin 22.x+，651 级驱动）

| API/扩展 | 状态 | 来源 |
|---|---|---|
| Vulkan 1.3 / 1.2 | ✅ 自 21.9.1（2021-09）起；VMA 选择 1.3 | AMD Vulkan 支持页 |
| `VK_KHR_shader_integer_dot_product` | ✅ RDNA2 暴露（支持 `DotProductInput4x8BitPacked` SDOT/UDOT） | Adrenalin 21.9.1 发布说明 |
| `VK_KHR_shader_float16_int8` | ✅ 16-bit float 存储/算术（packed fp16 2× 吞吐） | Adrenalin 19.11.1/21.6 发布说明 |
| `VK_EXT_subgroup_size_control` | ✅ 可强制指定 subgroup size（如 32/64） | Adrenalin 19.11.1 |
| `VK_KHR_shader_subgroup_extended_types` | ✅ fp16/int64 子组归约 | Adrenalin 21.x |
| `VK_EXT_shader_subgroup_ballot/vote/arithmetic` | ✅ 子组投票/归约（softmax/softmax-reduce 必需） | Adrenalin 20.x+ |
| `VK_KHR_shader_clock` | ✅ 着色器内时钟（微基准） | Adrenalin |
| `VK_KHR_shader_storage_buffer_storage_class` | ✅ SSBO（普遍支持） | Adrenalin |

**不可用 / 被 RDNA2 硬件缺失**：

| API/扩展 | 状态 | 说明 |
|---|---|---|
| `VK_KHR_cooperative_matrix`（及 nv2/2） | ⚠️ 不要用 | RDNA2 无 WMMA 硬件（矩阵核心从 RDNA3 才有）；扩展存在=软件模拟，llama.cpp 因性能灾难将其黑名单化（#12690, Intel 同理）。llama.cpp int8 coopmat 路径只覆盖 **RDNA3/RDNA4 (gfx110x/gfx120x)**，RDNA2 不在其列 |
| `VK_EXT_shader_float8` / `bfloat16` | ❌ RDNA2 无 | 25.10.x 扩展包面向 RDNA3+ |
| `VK_KHR_shader_bfloat16` | ❌ | 同理 |

**驱动政策**：Adrenalin 25.10.x 起 RDNA1/2 退出 "Expanded Vulkan Extension" 名单——新扩展不会再来，
但上述 2021–2022 年前的核心计算扩展（int dot / fp16 / subgroup）已永久保留，不影响我们。
RADV（Mesa 24+）：上述扩展全部支持，且支持强制 `requiredSubgroupSize`（subgroup_size_control）。

## 2. wave32 vs wave64 — 数据，不是信仰

llama.cpp（subgroup tuning，#12087）在 RDNA2 上实测收敛的结论：

| 内核 | subgroup | 备注 |
|---|---|---|
| `mul_mat_vec`（GEMV 类） | **32** | memory-bound、分支少，wave32 延迟更低 |
| `soft_max` | **64** | 归约密集，wave64 总吞吐更优 |
| `im2col` | 64 | |

即：**不是 "AMD = wave64"**。我们的派发表因此采用：memory-bound（gemv、attn-softmax）用
subgroup-friendly 的块尺寸（128），compute-heavy（moe act/reduce）用 wave64 对齐（256），
attn 保持 64 但需在 6650 XT 实测 wave32 vs wave64。**所有参数必须按 `subgroupSize` 运行时对齐**
（本实现已这样做：`local_size_x_id` + 特化常量，见 `vk_tune()`）。

## 3. 派发表（touka-engine vk_tune()，AMD 行）

| 内核 | 工作组 | 依据（待 6650 XT 实测校准） |
|---|---|---|
| gemv / gemm | 256（=4×wave64 或 8×wave32） | 经典 tile 尺寸，内存受限，占满 LDS 双发射 |
| attn | 64 | 对齐 llama.cpp soft_max=64 经验（softmax 归约占主导） |
| moe_act / moe_reduce | 256 | 计算密集（SwiGLU + dot），wave64 双发射 |

后续每次在 6650 XT 上跑 `bench` 后修正此表；标注 `[provisional]`，未实测前不视为最终。

## 4. 6650 XT 就位后的验证清单

1. `vulkaninfo --summary`：确认 driverVersion ≥ 22.x、`subgroupSize` 暴露值（预期 64）与
   `subgroupSupportedStages = COMPUTE`。
2. `shaderIntegerDotProduct == 1`、`shaderFloat16 == 1`、`shaderInt8 == 1`。
3. gemv/gemm 手跑 wave32 vs wave64（`vk_tune` 强制 subgroup，若 RADV/Adrenalin 允许指定
   `VK_EXT_subgroup_size_control` 则可以强制；否则只能调整 block size 近似）。
4. packed fp16 GEMM 试点（`VK_KHR_shader_float16_int8` + `f16vec2` 累加对 fp32 FMA 的收益）。
5. int8 dot（`SDOT`/`UDOT`）跑 K8V4 解码 dequant→int8 MMA 的对比；这是 6650 XT 的主要张量核替代路径。
6. 与 Vulkan T4（Turing, wave32）数据对照，确认派发表 AMD 行优于通用行。

## 5. coopmat 的最终立场

- **RDNA2：不启用**（硬件无矩阵单元；模拟路径实测极慢，llama.cpp#12690、#19075）。
- **T4：不启用**（charter §4 黑名单；VK coopmat 慢且有队列怪癖）。
- **RDNA3/Intel/Hopper**：未来作为独立分支开关（caps 位 + 设备白名单），非本里程碑。
