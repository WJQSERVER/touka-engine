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

### 5.3 Trellis 权重位流（DRAFT-TBD）

- 码本条目数：`4096`（`TOUKA_TRELLIS_CODEBOOK`）；码本驻留 shared memory，dequant 时按
  nibble 查表展开到 int8，再做 DP4A 点积。
- 具体排布参数（每层 group size、scale/zero-point 位置、nibble 顺序、尾部 padding）
  待真实权重对拍后写入本节。
- 在布局定稿前：CPU REFERENCE oracle 为唯一正确性基准；任何新内核必须对拍
  `trellis_gemv` / `prefill_gemm_idot` / `attn_k8v4_gqa3` / `trellis_moe_fused`。

### 5.4 packed 权重头（已实现，ABI v1 不变）

`trellis_gemv` / `prefill_gemm_idot` 的 `w_packed` 支持自描述头，**无头则按 fp32 旧路径**：

```
offset 0  : magic   u32  0x51385154 ("TQ8Q")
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
`trellis_gemv` 走 DP4A。无头 → 回退 fp16 HMMA / fp32 GEMV，行为与之前逐位一致。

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

### 9.4 待第二轮探查确认

- config.json：真实 head 数、head_dim、滑窗/全局层分布
- manifest.json / split.json schema
- layer_XX_meta.json 内容（每层几何）
- cold.bin 页表布局（§4 DRAFT-TBD 的答案）
