# T4 部署里程碑：RHT 烘焙后首个真实推理输出（2026-12-07）

## 状态

`forward_init -> OK` + 端到端生成第一段非纯乱码输出：

```
prompt: "Hello" (temp=0, 8 tokens)
output: "marineWor駺459skoolges Company㑤"
```

管线全通：tokenizer(199998) → embed(mmap) → 48 层执行（96 projections）→
lm_head packed int8（461 MB，首次真实加载）→ 输出。

## 本次会话修复链（全部已推送）

| # | 修复 | 效果 |
|---|------|------|
| 1 | 全局 trellis LUT（luts.safetensors F16）+ scales F16→F32 | converter 不再 SEGV / 垃圾权重 |
| 2 | head 混合格式（b5-b7 = rtr4/3/2 走全局 LUT） | head 200058 行完整转换 |
| 3 | ht 斐波那契哈希 32 位回绕 | ht3 LUT 索引越界 SEGV 消除 |
| 4 | kron y1/T 循环重排 + 融合 permute | apply_rht 621→105 ms（dev） |
| 5 | kron_left A^T 行访问 | v_proj 双侧 121 s→1.7 s（Colab） |
| 6 | pthread 2 线程跨层 + 续传 + 去掉无用 sha256 | convert 35 分钟→~4 分钟 |
| 7 | cold.bin 占位（P5 前临时） | repo_open 通过，serve 真实启动 |

## 剩余正确性缺口（按影响排序）

1. **MoE 专家权重缺失（最大）**：kept 专家位流（dn_ht2/dn_ht3/gu_ht2，~2.7 GB
   压缩位流）没有被 converter 转换，forward 的 MoE 路径没有专家数据。稠密化
   全部 kept（10.7 GB int8）超 T4 显存——需要官方同款策略：位流按需解码
   （GPU trellis/nvfp4 kernel 或 host 分页缓存）。**这是输出语义混乱的主因**。
2. cold.bin：官方为 24 个 per-layer `layer_XX_cold.bin`（~4 GB），converter/runtime
   需适配 per-layer 布局（当前单 blob 假设）。
3. 线性注意力（20/24 层）的 memory state 管线与 l18_memory_* 的加载接线待验证。
4. embed/router 的 RHT 不适用（未量化 ✓），但 embed_int8.bin 的解码路径待核对。

## 运维教训（会话卫生）

- Colab 免费层对无交互+重负载 VM 的回收窗口 ~15-25 分钟；exec 轮询有保活效果
- `pkill -f` 会匹配自身 shell 命令行（两次踩坑）——用 `[s]erve` 类正则规避
- convert 必须保持 <10 分钟（续传 + 并行 + 矢量化已达成 ~4 分钟）
- T4 池开窗不可预测（12h 内 36 次失败后连续 2 次成功）；自动化重试有效
