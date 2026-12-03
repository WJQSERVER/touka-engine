# Attention 实现状态（touka-engine）

> 结论先行：**当前不是完整的 FlashAttention**。已实现的是「单 pass online softmax 融合 decode
> attention」+「分页 KV + split-K/merge」，缺的是 FlashAttention 的 IO 感知分块、SRAM tiling、
> 张量核矩阵乘与 warp 流水线。下面逐项对照，避免把「online softmax」误当成「FlashAttention」。

## 1. 现状对照表

| 特性 | FlashAttention 典型特征 | touka 现状 |
|---|---|---|
| Online softmax（单遍、不物化 S×D 分数矩阵） | ✅ | ✅ 已有（CUDA + VK GLSL） |
| 融合 V 累加，避免二次扫描 | ✅ | ✅ 已有（shared/寄存器累加器） |
| Q/K/V 分块 tiling 到 SRAM（IO 感知） | ✅ | ❌ 未做（K/V 仍从 global 直读） |
| 张量核（HMMA/IMMA）做 QKᵀ / PV | ✅ | ❌ 未做（fp32 FMA） |
| 分页 KV（block table + 物理页） | flash-decoding/vLLM 风格 | ✅ 已有（plugin 私有导出） |
| Split-K + partial softmax merge | flash-decoding | ✅ 已有（最多 64 splits） |
| K8V4 量化 KV 的 FA 变体 | llama.cpp / TRT-LLM | ❌ 未做（K8V4 位流仍 DRAFT） |
| CUDA graph / warp 专门化流水 | FA3 | ❌ 未做 |

## 2. 现有实现与实测（T4 / sm_75）

| 路径 | 形态 | slide (S=4096,W=1024,D=128) | global (S=4096,D=128) |
|---|---|---|---|
| CUDA 早期 3-pass | 每 head 一线程，3 次扫 K/V | 553 ms | 2.21 s |
| CUDA 融合单 pass | 每 head 一线程 + shared 累加器 | 12.8 ms | 50.9 ms |
| CUDA warp-per-head | 每 head 一 warp，寄存器累加器 | 1.03 ms | 4.08 ms |
| **CUDA split-K + merge（现行）** | 每 kv head 一 warp，3 个 query head 共享 K/V | **909 µs** | **938 µs** |
| VK 融合单 pass（GLSL） | 每 invocation 一 head + local 累加器 | 23.6 ms | 98.3 ms |

CUDA 侧现为 **split-K + merge**：token 区间切块后各 block 产出 partial online-softmax 状态，
再由 merge kernel 合并（合并代数由 `tests/test_attn_split_merge.c` 在 CI 中固定）。
3 个 query head 共享同一 kv head 的 K/V 行读取（每 kv head 一 warp），消除 3× 冗余流量。

分页路径（plugin 私有导出 `touka_tensor_attn_paged_dev`，v1 vtable 不变）：
页大小 P=16 tokens，block table 做逻辑页→物理页置换（验证分页确实生效），
known-answer 对拍 CPU oracle（容差 2e-3 相对误差）。同一 kv head 的 K/V 页由 3 个
query head 共享读取（消除 3× 冗余流量）。

| 分页实现 | S=4096 | S=131072 | 有效带宽 |
|---|---|---|---|
| 每 head 一线程（串行） | 62.5 ms | 1.65 s | 0.6 GB/s |
| warp-per-head（寄存器累加器） | 7.7 ms | 158 ms | 6.8 GB/s |
| + split-K/merge（≤64 splits） | 4.0 ms | 14.3 ms | 75.1 GB/s |
| + 3 个 query head 共享 K/V 读取 | 7.7 ms* | 11.8 ms | 90.8 GB/s |
| **+ splits 调优（512 tok/片，上限 256 片）** | **2.02 ms** | **10.92 ms** | **98.4 GB/s** |

\* 小 S 时 split 数不足导致并行度下降（后续把 split 下限改为 512 tokens/片、上限 256 片修正）。

合并代数已用本地 Python 复现验证（partial online softmax 合并 vs 单遍结果误差 2.4e-17）。

## 3. 架构约束

- **ABI v1 冻结**：`attn_k8v4_gqa3` 签名不变；分页、split-K 等能力通过插件私有 `_dev` 导出暴露，
  由上层调度器（Phase 3 pager）调用，避免频繁 bump ABI。
- **scratch 生命周期**：split-K 的 partial 缓冲由插件按需 `cudaMalloc`，**按 stream 分槽**
  （`g_attn_scratch[stream]`），多 stream 并发调用不会互相覆盖；`shutdown` 时释放。
- **split-K 粒度**：由 `multiProcessorCount` 决定（每 SM 至少一个 split、单片不少于 32 token、
  上限 512 片）。此前固定 512 token/片，slide（span=1024）只切出 2 个 block，40 SM 里 38 个空闲。
- **访存提示**：K/V 用 `__ldcs` 流式加载（只读一遍，优先从 L2 淘汰），保护 T4 仅 4 MB 的 L2；
  q 的三个 query head 切片在 token 循环外提到寄存器。
- **正确性基线**：CPU REFERENCE oracle（`attn_k8v4_gqa3`）为唯一判定标准；
  分页路径的 oracle 镜像同一 online-softmax 代数（逻辑 token 升序）。

## 4. 下一步（按收益/风险排序）

0. **已完成（Tier 0，不依赖新格式）**：split-K 粒度按 SM 数自适应；attention 的 q 提寄存器、
   block table 按页查表、`__ldcs` 流式 K/V；MoE 改为 warp-per-row 全卡并行（原为 1 block/专家）；
   删除 fp16 模拟累加的 int8 路径（改走 native IMMA int32，数学无条件精确）；
   新增真实几何 prefill GEMM bench（`touka_gemm_bench`）。
1. **Q/K/V 分块 tiling（真正的 FA 内核）**：按 tile 载入 K/V 到 SRAM，循环内做 QKᵀ→softmax→PV，
   消除对 global 内存的重复依赖；fp16 HMMA 路径可复用已验证的 `wmma` 片段。
   当前分页路径的 3 个 query head 会重复读同一份 K/V 页，shared-memory tile 可直接省掉这 3× 流量
   （75 GB/s → 理论上限 ~225 GB/s）。
2. **K8V4 量化 FA**：等 K8V4 位流定稿后，走 int8 dot + LUT 解包，配合 DP4A。
3. **张量核 PV**：`mma.m16n16k16` fp16 做 PV 累加，fp32 收尾。
4. **warp 专门化 / CUDA graph**：进一步压 launch 与调度开销（Phase 4 serve 路径）。
