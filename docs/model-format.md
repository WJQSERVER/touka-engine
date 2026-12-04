# LAMQ 模型仓库格式规范（DRAFT v0.1）

> **状态：DRAFT**。官方 LookAtMyQuant 仓库（Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB）尚未获取，
> 本规范由 touka-engine 自持：`touka-gen-fake-model` 按 spec 生成测试模型，`touka verify` 按
> spec 校验。真实仓库到位后，差异记录进 §9 差异追踪表（plan v1.1 §1 / 风险 R1）。
>
> **架构约束（R1 缓解）**：加载器按"布局描述符"抽象 —— 张量排布、位流参数、分页粒度全部由
> `split.json` 元数据驱动，核心解码核不硬编码布局。

## 1. 仓库目录结构

```
<model-dir>/
├── split.json          # 清单：版本、文件列表（含大小与 sha256）
├── *.safetensors       # 张量数据（热核心权重、路由器、词表等）
└── cold.bin            # 冷专家分页存储（布局见 §4，当前 DRAFT-TBD）
```

## 2. split.json

```json
{
  "format_version": 1,
  "files": [
    { "path": "weights.safetensors", "bytes": 123456, "sha256": "…64 hex…" },
    { "path": "cold.bin", "bytes": 5370000000, "sha256": "…" }
  ]
}
```

| 字段 | 类型 | 约束 |
|---|---|---|
| `format_version` | integer | ≥ 1，≤ 2^32-1；加载器拒绝未知大版本 |
| `files[].path` | string | **必须**是相对路径：非空、无反斜杠、无 `..` 组件、无空组件、无控制字符、非绝对路径、无盘符（安全策略见 `touka_repo_path_is_safe`，违反即 `TOUKA_ERR_INVALID_ARG`） |
| `files[].bytes` | integer | 文件字节大小；加载器与实际映射大小强校验（不匹配 → `TOUKA_ERR_FORMAT`） |
| `files[].sha256` | string | 可选：非空则加载器全量校验（不匹配 → `TOUKA_ERR_FORMAT`）；留空跳过（超大 cold.bin 可留空，后续按页校验） |

## 3. safetensors 约定

- 文件布局：`[u64 LE header_len][header JSON][data]`，`header_len ≤ 64 MiB`（引擎侧安全上限）。
- header JSON：`{ "<tensor name>": { "dtype": "F32", "shape": [ … ], "data_offsets": [start, end] }, "__metadata__": { … } }`。
- `data_offsets` 相对 header 末尾（即绝对偏移 = `8 + header_len + start`）；引擎校验
  `start ≤ end`、`8+header_len+end ≤ file size`、`prod(shape) × sizeof(dtype) == end - start`。
- 支持的 dtype：`F64 F32 F16 BF16 I64 I32 I16 I8 U8`；未知 dtype → `TOUKA_ERR_FORMAT`。
- `__metadata__` 块被跳过（但必须结构合法）。
- 张量名：plain ASCII，不支持转义名（含 `\` 的 key 直接拒绝）。

## 4. cold.bin 冷专家分页（DRAFT-TBD）

- 页粒度：`16384` 字节对齐（`TOUKA_COLD_PAGE_ALIGN`，charter §2.2）。
- 页表描述：**TBD** —— 等真实仓库对拍后固化（页大小、专家索引 → 页映射、逐页 sha256）。
- 加载策略契约（已冻结）：冷专家池为固定大小 Host Arena，水位线见 charter §5.1；
  页释放必须走 `touka_pal_map_dontneed`（Linux MADV_DONTNEED 语义）。

## 5. Trellis 位流与量化执行策略

### 5.1 选型（本项目已定，2026-12）

**4-bit 权重（Trellis/查码表）+ int8 激活；decode 走 DP4A GEMV，prefill 走 IMMA/HMMA GEMM。**

| 阶段 | 执行路径 | 依据 |
|---|---|---|
| Decode（M≈1，内存受限） | LUT dequant → int8 → DP4A GEMV（`__dp4a` + shuffle 归约，8 rows/block） | T4 带宽 ~320 GB/s；4-bit 相对 fp16 省 75% 显存流量。sm_75 无 4-bit WMMA，量化权重必须 LUT 解包后在寄存器内点积；与 llama.cpp Q4_K/Q8_0 decode 路径一致 |
| Prefill（大 M，算力受限） | int8 → IMMA GEMM（`mma.m8n8k16`，wmma s8 fragment，16×16×16）；fp16 → HMMA GEMM 兜底 | sm_75 张量核算力过剩；int8 IMMA 三组合成用例对拍 CPU int oracle 全 0 误差；fp16 HMMA 实测 117.7 GFLOP/s（~2.4× fp32 基线） |
| KV cache | K8V4：K int8 + V 4-bit，per-head scale；16-row paired head-major | 与 128K 上下文的 anti-swap 预算对齐；CUDA 侧用 IMMA/DP4A，VK 侧用 subgroup dot |
| MoE 冷专家 | 4-bit 权重按 §4 分页驻留 Host Arena，expert-sorted dispatch | 保持 swap delta = 0 的预算约束 |

执行路径可以在不变更 ABI 的前提下演进（插件 vtable 冻结的是算子签名，不是内核实现）；
上表是**算子/数据通路层面的决定**，不是最终 bitstream 布局。

实测基线（Tesla T4 / sm_75，2026-12-03，`colab/t4_validate.py`，M=K=4096）：
int8 DP4A GEMV **68.3 µs / 245.7 GB/s**，host int oracle 对拍 `mismatch=0`；
同尺寸 fp32 GEMV 796.5 µs / 10.5 GFLOP/s（约 **11.6×** 加速）。
fp16 HMMA GEMM 117.9 GFLOP/s；int8 IMMA GEMM 三组 `max_abs_err=0`。
GQA-3 attention（S=4096，D=128，window=1024）单 pass 在线 softmax + split-K/merge：
slide 909 µs / global 938 µs（原 3-pass 553 ms / 2.21 s，~600–2360×），
`max_abs_diff < 1e-7`（A3 容差 2e-4）。VK 同构 GLSL（invocation-local acc，MAX_D=256）
在 lavapipe 上 23.6 ms / 98.3 ms。MoE 并行 expert dispatch（每专家 256 线程 + slot 归约）
52.6 ms → 2.18 ms（~24×）；fused QKV 单 launch 111–126 µs，三次独立 launch 317–369 µs（~2.9×）。
128K 分页 attention（block table + 3-head 共享 K/V + split-K）10.92 ms / 98.4 GB/s，
known-answer 对拍 PASS。CUDA 5 算子 + VK 5 算子 A3 ladder 全 PASS。

### 5.2 KV cache 量化格式 K8V4（DRAFT v2，2026-12）

**为什么必须量化**（charter 128K 的硬约束，不是可选项）：

| 格式 | 128K × 8 kv heads × D=128 × 32 层 | 能否装进 16 GB T4 |
|---|---|---|
| fp32 | **32.0 GiB** | ❌（权重已占 ~9.5 GB） |
| K8V4（K int8 / V int4） | **6.0 GiB** | ✅（预算 ~6.5 GiB） |

#### 5.2.1 内存布局

```
k_pool      : [KV][pages][P][D]        int8       K（对称量化，per-page scale）
v_pool      : [KV][pages][P][D/2]      uint8      V（每字节 2 个 int4，低半字节在前）
page_scale  : [KV][pages][2]           fp32       [0]=k_scale, [1]=v_scale
block_table : [KV][pages]              int32      逻辑页 → 物理页（-1 = 未映射/已换出）
```

- **页粒度 `P`**：16 tokens（与冷专家分页 `TOUKA_COLD_PAGE_ALIGN` 同源思路，便于统一换出）。
- **量化方式**：per (kv head, page) 对称量化。K 用 `int8 [-127, 127]`，V 用 `int4 [-8, 7]`
  （补码），scale = `amax / 127` 与 `amax / 7`。
- **GQA-3**：3 个 query head 共享同一 kv head 的物理页，读取只发生一次。
- **反量化位置**：K 在 score epilogue 乘 `k_scale`（内层循环保持纯整型→float FMA）；
  V 在整个 token 循环结束后一次性乘 `v_scale`（每 token 只做一次移位+掩码解包）。

#### 5.2.2 为什么不是 LUT/码本路径

4-bit **权重**（trellis）适合码本 + DP4A，因为权重矩阵大、LUT 查表可摊薄。
4-bit **KV cache** 则是每 token 一次小向量操作，码本查表会把 shared memory 访存
变成新的瓶颈；直接补码 int4 解包（`>>4` / `&0xF`）只有两条整数指令，更贴近带宽上限。

#### 5.2.3 验证与实测

- 工具：`tools/k8v4_test.c` → 分别报告 **pack_err**（打包/解包+注意力代数 vs 反量化 oracle，
  容差 2e-3 相对）与 **quant_delta**（量化本身带来的偏差，单列不判 FAIL）。
- 位置：Colab T4 全量验证第 5f 步（`colab/t4_validate.py`）。
- 与 fp32 分页路径共用同一个 split-K/merge 与 block-table 语义。

### 5.3 Trellis/ht 权重位流（**已破解并实现，2026-12-04**）

字节级证据来自 `colab/refmt_probe.py` 对真实仓库的探查（仅 Colab 内下载）：

| 格式 | codes dtype/shape | 语义 |
|---|---|---|
| `lm8` / `lm6` | **U8** `[m·ceil(n·k/8)]` | k-bit **有符号值**直接位包（MSB-first） |
| `rtr4` / `rtr3` / `rtr2` | **U32** `[m, ceil(n·k/32)]` | k-bit **levels 索引**流，MSB-first |
| `ht3` / `ht2` / `ht1` | **U32** `[m, ceil(n·k/32)]` | 同 rtr，levels 表不同 |
| `levels` | F32 `[2^k]` | 索引→实际值映射 |
| `signs_in` / `signs_out` | F16 / I8 | 按列 / 按行的符号翻转（"rot"） |
| `scales` | F16 `[m]` | per-row 量化 scale |

**关键判定**（shape 算术，非猜测）：`q_proj_codes` 为 `U32[3072, 288]`，而
`n·k/32 = 2304×4/32 = 288` 完全吻合 → 索引按 32-bit word 打包；
`k_proj_codes` 为 `U32[1024, 216]`，`n·k/32 = 216` 吻合。
`v_proj_codes` 为 `U8[1769472]`，`m·ceil(n·6/8) = 1769472` 吻合 → lm 是直接数值流。

**实现**：`tools/refmt_decode.c` 的统一 k-bit 解码器 + 正确解析 `layer_XX_meta.json`
（brace matching，`lin_` 张量名前缀，逐层 fmt 分派）。
layer_00 / layer_01 共 10 个 linear 全部解码成功并 re-emit 为 touka packed int8
（`touka_pack_hdr` 格式，可直接喂 vtable 的 int8 路径），**0 DRAFT**。

### 5.3a 官方仓库 → touka 格式转换（已实现，2026-12-04）

`tools/refmt_decode.c convert <official-repo> <out-dir>` 已实现完整转换：
- 遍历 `layer_XX_packed.safetensors` + `layer_XX_meta.json`（24 层）
- 每层解码全部 linear（rtr4/ht3/lm6/lm8 等）→ 重新量化为 touka packed int8
- 输出标准 safetensors（loader 直接可读）+ touka `split.json`（含 sha256 + bytes）
- 辅助文件（luts/routers/embed/head/l18）按原名复制

**Colab 实测（`colab/convert_repo.py`）**：24 层 120 个 linear 全部转换成功，
`split.json` 的 `format_version=1`、24 个文件全部存在且尺寸/sha256 匹配。

**未实现**：完整端到端 forward（embed → 24 层 → lm_head → sample）。
当前 SSE server 的 `next_token` 仍是 stub；把转换后的权重接进推理循环是下一步。

### 5.4 packed 权重头（已实现，ABI v1 不变）

`trellis_gemv` / `prefill_gemm_idot` / `trellis_moe_fused` 的 `w_packed` / `expert_ptrs`
均支持自描述头，**无头则按 fp32 旧路径**：

```
offset 0  : magic   u32  0x51385154 ("TQ8Q")          MoE 变体: 0x514D3854 ("TQ8M")
offset 4  : version u32  = 1
offset 8  : dtype   u32  = 1 (INT8)
offset 12 : M       u32  行数（输出维度）
offset 16 : K       u32  归约维度
offset 20 : data_off u32 int8 载荷字节偏移（M*K 字节）
offset 24 : scale_off u32 fp32 per-row scale 偏移（M 个）
offset 28 : flags   u32  必须为 0
offset 32..63: reserved
```

有头 → `prefill_gemm_idot` 走 IMMA（int32 累加，数学无条件精确）+ per-token 在线激活量化；
`trellis_gemv` 走 DP4A；`trellis_moe_fused` 走 int8 gate/up/down。无头 → 原 fp32/fp16 路径，
行为与之前逐位一致。

**MoE int8 实测（T4）**：H=2304/I=1152/E=128/top-8 下 **582–618 µs vs fp32 1162–1175 µs（1.9×）**，
权重流量 **254.8 MB → 63.8 MB（3.99×）**，对拍 `max_abs=4.07e-08`。

## 6. 校验与安全

| 检查 | 时机 | 失败行为 |
|---|---|---|
| split.json JSON 结构合法性 | 打开仓库 | `TOUKA_ERR_FORMAT` |
| 路径安全（§2） | 逐 file | `TOUKA_ERR_INVALID_ARG` |
| 映射大小 vs `bytes` | 逐 file | `TOUKA_ERR_FORMAT` |
| safetensors 头/偏移/形状一致性 | 逐 tensor | `TOUKA_ERR_FORMAT` |
| sha256 全量校验（sha256 字段非空时） | 逐 file | `TOUKA_ERR_FORMAT` |

## 7. 布局描述符（实现说明）

加载器不允许在解码核中硬编码：层名模式、页粒度、位流参数均来自 split.json / 头元数据。
新增字段 → 向后兼容（未知字段忽略）；删除/改义字段 → `format_version` 递增。

## 8. 已知与官方格式的潜在差异（占位）

- 官方 split.json 的实际 schema 字段名未知（`path/bytes/sha256` 为 DRAFT 命名）。
- cold.bin 页表、Trellis 位流参数未知（§4/§5 为 DRAFT-TBD）。
- 获取官方仓库后：跑 `touka verify <repo>`，把每一处偏差填入 §9 并更新加载器元数据层。

## 9. 差异追踪表

> **2026-12-04：官方仓库已可访问**（`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`，
> HF API sha `5e4fec65`，lastModified 2026-11-30，9602 downloads）。以下差异来自
> `colab/inspect_repo.py` 的元数据探查（文件清单 + safetensors 头部，未下载权重）。

### 9.1 仓库结构对照

| 官方实际 | 我们的 DRAFT 假设 | 判定 |
|---|---|---|
| `layer_00..23_{cold.bin, meta.json, packed.safetensors}` 三件套 × **24 层** | 任意层数 + cold.bin 单文件 | ✅ 接近（逐层三件套）；**层数 = 24** |
| `split.json` + `manifest.json` 双清单 | split.json 单清单 | ⚠️ 多一个 manifest.json，schema 待解析 |
| `luts.safetensors`（全局码本） | trellis 码本驻留 smem | ⚠️ 码本是**文件级**张量，非每层内嵌 |
| `routers_effort0.safetensors` | 路由器在层内 | ⚠️ 路由器独立成文件（"effort0" 暗示多 effort 档） |
| `l18_memory_flash.bin` + `l18_memory_ram.safetensors` | l18 单一混合记忆 | ⚠️ flash/RAM 分离存放 |
| `head_packed.safetensors` + `embed_int8.bin` | 词表在 safetensors 内 | ⚠️ 词表独立 int8 bin |

### 9.2 架构差异（重大）

| 项 | 官方实际（safetensors 头反推） | 我们原假设 | 影响 |
|---|---|---|---|
| **attention 类型** | `lin_self_attn_{q,k,v,o}` + `relative_position_bias` —— **线性自注意力** | 标准 softmax attention + KV cache | **KV cache 容量问题可能整体不存在**；K8V4/分页 attention 的定位从"必需"降为"保险" |
| **hidden_size** | **2304**（`signs_in: [2304]`、`pkm.w_q: [512, 2304]` 反复出现） | 512~4096 测试几何 | 所有 bench 几何需重校 |
| **层数** | **24** | 32 | 容量账 ×0.75 |
| **MoE 专家** | `gu_ht2/ht3`（gate-up，56 专家）+ `dn_ht2/ht3`（down，46+10） | 每层统一 expert 结构 | down 投影分组，dispatch 要适配 |
| **L18 记忆** | PKM `k1/k2: [4, 1024, 64]`（4×1024 slots，64 维）+ 双 oblique 树（4545 + 333 节点） | 1M-slot PKM + rank-16 树 | 规模差 ~256×，实现规划重写 |

### 9.3 量化格式差异（重大）

官方是 **Trellis 分层码本**，不是朴素 int8：

```
<proj>_codes:  [out, K/16]   码字流（每码字覆盖 16 输入维）
<proj>_scales: [out]         per-row scale
<proj>_signs_in: [in]        输入符号向量（signs_in/signs_out 成对）
<proj>_levels: [256]/[64]    码本电平
```

且 `head_packed` 显示 **b0..b7 八级码本**（levels 256/256/256/64/64/...，`b7_codes: [68986, 144]`），
与我们单级 `TOUKA_TRELLIS_CODEBOOK = 4096` 假设不同。**dequant kernel 需按此重设计。**

### 9.4 第二轮探查结果（config/manifest/split/layer_meta 全部到手，2026-12-04）

#### config.json —— 架构定论

| 项 | 官方值 | 对我们计划的影响 |
|---|---|---|
| 架构 | `Inkling2LoopForConditionalGeneration`（`inkling2_loop`） | 多模态（vision + MTP），我们只做 text_config 部分 |
| **model_max_length** | **1,048,576（1M）** | charter 的 128K 是保守目标，格式本身支持 1M |
| hidden_size / layers | **2304 / 24 层** | 所有几何重校 |
| **attention heads** | **24 query / 8 KV**，head_dim=128 | **KV=8 确认**——我们的测试几何恰好是对的！ |
| **attention 类型** | `d_rel=16, rel_extent=1024, sconv_kernel_size=4` + `local_layer_ids`（20/24 层局部）| **混合架构**：20 层是**短卷积/相对位置线性注意力**（rel_extent=1024 即滑窗 1024），4 层（5,11,17,23）是全局 softmax attention |
| sliding_window_size | 1024 | 与我们 ladder 的 W=1024 一致 |
| **MoE** | **128 路由专家 / top-8 / 0 共享**，intermediate=1152 | 我们 ladder 的 E=8/top-2 是缩样；真实是 128/8 |
| loop_config | core 6..18，**num_passes=3**（12 层循环 3 次） | "48 遍层计算"的出处：24 层中 12 层 × 3 pass |
| quantization_config | **modelopt NVFP4** | 官方头声明 NVFP4，但 manifest 显示实际是混合 fmt（见下） |

#### manifest.json —— 量化格式定论（`inkling2-packed-v1-sqyfr`）

**8 种格式 ID 混合使用**：`ht1/ht2/ht3`（哈希表码本）、`rtr1..rtr4`（rotational trellis）、`nvfp4`。
每层每个投影独立选 fmt（layer_00_meta.json 证实）：

```
q_proj:   rtr4 (K=4096, k=4)     o_proj.linear: rtr4
k_proj:   ht3 (K=1024, k=3, g=2, hash_mult=2654435761)
v_proj:   lm6 (k=6, out_rot)     rel_pos_bias: lm8/rtr4
```

LUT 尺寸：ht2→[512,4]、ht3→[1024,2]、rtr*→[4096]、nvfp4_e2m1→[16]、nvfp4_e4m3→[256]。
**packed_text = 8.85 GB**（不是仓库名里的 5.6 GB——那是未 pack 的原始量化）。

#### split.json —— 冷热分页定论（§4 DRAFT-TBD 的答案）

```
static_budget_bytes: 2,600,000,000   ← 热专家预算 2.6 GB
kept_experts: 1059 (2.598 GB)  /  cold_experts: 2013 (5.353 GB)
page: 16384                          ← 与 TOUKA_COLD_PAGE_ALIGN 一致 ✅
embed: embed_int8.bin (200058 × 2304, scales_offset=460933632)
```

每层 `cold_file` + 专家表：`kept: true` 的进 packed.safetensors（`loc` 索引），
`kept: false` 的进 cold.bin（`off/len` 字节区间 + gu/dn 的 codes/scales 计数）。
**这就是我们 pager 要实现的精确布局。**

#### l18 —— L18 混合记忆定论

```
pkm:  sub_k=1024, n_heads=4, key_dim=64, top_k=16, emb_dim=256, num_rows=1,048,576
tree: rank=16, route_dim=64, 2 棵树 (4545/333 节点, max_depth=20)
```

**PKM 是 4×1024 sub-keys → 1M 行检索表**（我们"1M-slot"假设对，之前从 safetensors
shape 误读为 4×1024 总量）；tree rank=16 与 vtable 注释一致 ✅。

#### head_meta.json —— 输出头八级码本

`kb0..kb7`：lm8(1024行) → lm8(3072) → lm8(4096) → lm6(8192) → lm6(16384) →
rtr4(32768) → rtr3(65536) → rtr2(68986)，**分级存储**（小行数高精度、大行数低精度）。

### 9.5 修正后的容量账（128K，KV=8，D=128，24 层）

| 项 | 计算 | 大小 |
|---|---|---|
| 全局 attention 层 KV（4 层：5,11,17,23） | 128K × 8 × 128 × 4B × 2 × 4 层 | **4.0 GiB**（fp32）/ 2.0 GiB（fp16） |
| 线性注意力层状态（20 层，O(1)） | rel_extent=1024 的固定窗口 + sconv | **~常数**（每层 ~1024×2304×2B ≈ 4.5 MiB，20 层 ≈ 90 MiB） |
| **KV 合计（fp16 全局层）** | | **~2.1 GiB** |
| 权重（packed_text） | manifest | 8.85 GB |
| 冷专家（Host Arena 分页） | split.json | 5.35 GB（磁盘，不占显存） |

**你原计划的 1.50 GB 与此对上了**：20/24 层是线性注意力（O(1) 状态），
只有 4 个全局层需要 O(S) KV cache —— **1M 上下文也只需 ~16 GiB fp16 KV**。
128K 下 fp16 全局层 KV = 2.0 GiB + 线性层 90 MiB ≈ **2.1 GiB**，
K8V4 量化后 ≈ **0.79 GiB** —— 比原计划（1.50 GB）还小，因为原计划按全层 KV cache 估。
