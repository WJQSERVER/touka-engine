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

## 5. Trellis 位流（DRAFT-TBD）

- 码本条目数：`4096`（`TOUKA_TRELLIS_CODEBOOK`）。
- 位流排布按 Subgroup 重排以支持 128-bit uvec4 合并读取（charter §6）—— 具体排布参数
  待真实权重对拍后写入本节。
- K8V4 KV 布局沿用 Inkwell 16-row paired head-major（charter §6）。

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

| # | 差异点 | DRAFT 假设 | 官方行为 | 处置 |
|---|---|---|---|---|
| — | （待官方仓库到位后填写） | — | — | — |
