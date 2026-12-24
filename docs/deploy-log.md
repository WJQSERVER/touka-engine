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

## 2026-12-08：P5a 完成实现 + 部署受阻于 HF 限速

### 已落地（dc597e9..4cb8144）
- **重大发现**：`moe_ptrs` 从未填充——**此前所有部署的 MoE 分支被静默跳过**
  （42.6 tok/s 是无专家状态）
- P5a 管线：converter 解码 kept 专家（ht2/ht3/rtr4，nvfp4 93/1059 延后 P5b），
  输入侧 RHT 烘焙（gate=行 0..1151 / up=1152..2303，官方 chunk(2)），写
  `experts_layer_XX.bin` payload（64B 头 + gate/up/down int8 + scales）
- runtime：`moe_bufs[128]` 真实 buf 句柄（替换不健全的 float* 别名强转），
  forward_init 武装全部转换层；cold/未转换 id 共享零 payload（零贡献）
- VRAM：1059 kept × 7.98 MB = 8.45 GB + 既有 2.5 GB ≈ 11.3 GB < 16 GB ✓
- experts 转换并行化（2 workers，~26→13 min）+ resume（ids 纯 split.json 派生）

### 部署受阻
16:08 会话：build ✓ → 权重下载遭 HF 深度限速（13 层 0 字节、共享文件截断、
HTTP/2 err 92 循环、0 MB/s）。curl 加固（--retry 8 -C - + 大小校验）已推送；
rescue 断点续传未能抗住限速。**会话已释放**（卫生规则），自动化每 20 分钟
重试，下次窗口自动完成部署 + P5a 验证。

## 2026-12-08（深夜）：P5a 验证推进至最后一公里

23:07 会话（VM 存活 ~75 分钟）完整走通：
- curl 加固生效：下载 6 分钟零损坏 ✓
- convert 全链 ✓（层 4-7.5 s/ea + **experts payloads 24 层全生成**，每层 24-48
  payloads / 182-365 MiB，总量 ~7.2 GB）
- loader 层全通：split.json 51 条（24 层 + 24 experts + lm_head + aux）逐一
  mmap + sha256 校验通过（repo_open -> OK）

**新修复**：
- cold.bin 占位必须 >=4 字节（pal 的 mmap 4 字节下限；0 字节 = EINVAL =
  FORMAT）——此 bug 曾让 15:38 之后的所有 repo_open 失败
- experts manifest 的 layer 前缀匹配（"layer": 1 误配 "layer": 12）

**剩余**：H2D 加载（7.2 GB @ PCIe ~6-8 GB/s ≈ 12-15 min）+ 推理——总窗口
需求 ~50 分钟，贴着 VM 寿命上限（~75 min 上限但回收随机）。全流程已无状态
损失（脚本全自动 + resume），等下一个无事故窗口。

## 2026-12-10：MoE + attention 门控全链修复（4 个结构 bug）

golden 对拍（官方 python reference vs 我的 payload，layer 0 expert 0）：
- dn/gu 解码 + RHT 烘焙 **完全正确**（rel err 3.6-3.8% = int8 噪声；
  gate=行 0..1151 chunk(2) 确认，alt 分割误差 10×）

修复序列（每项都改变了输出形态）：
| # | bug | 修复 |
|---|-----|------|
| 1 | MoE payload magic 用了 PACK_MAGIC（TQ85Q）而 plugin 按 TQ8M 分派 int8/fp32 | 0x514D3854；曾导致 fp32 kernel 读 int8 |
| 2 | kernel 缺 softcapped SwiGLU | tanh(g/4)·4 × sigmoid(g) × tanh(u/25)·25 |
| 3 | dispatch 传全 128 buf 表，plugin 按选择序索引 → 每 token 永远用 experts 0..7 | 调用前按 ids gather |
| 4 | router 权重用 softmax(logits)；官方是 sigmoid 归一化 | 1/(1+e^-l) 归一 |
| 5 | **block 结构**：MoE 读 attention 前的 norm + 残差双重错误 | 官方 pre-norm×2：h+=attn(norm(h)); h+=moe(norm(h)) |
| 6 | **o_gate 从未接线**（96/96 只含 q/k/v/o） | 第 5 投影加载 + gate_mul_dev kernel（attn×sigmoid(gate)） |

输出演化：`!!!!!!!!` →（magic）`!!!!!!!!` →（softcap）不同乱码 →（gather+sigmoid）
→（pre-norm×2）多语言词汇 →（**o_gate**）"relevante ... discusses aqueles"
——**完整词汇与形态学开始出现**。TPS 20.9（MoE 在跑）。

### 剩余缺口（按预期影响）
1. rel_pos_bias（20/24 线性 attention 层的位置偏置，未加载未接线）
2. loop message gates（12 core × 3 passes 的 {q,k,v,mlp}_message_gate，
   loop_gate_rank=64——当前 48 execs 是裸重复）
3. nvfp4 专家（93/1059 个零 payload）+ per-layer cold.bin 分页
4. final_logit_softcapping（30.0）
5. l18_memory_ram/flash 的接线

## 2026-12-10（深夜 2）：尺度修复 + 诊断基建

- **route_scale 8.0** 落地 kernel（官方 config route_scale: 8.0 确认，
  w/sum × 8）——第一次部署后输出变为符号乱码 = MoE ×8 放大既有偏差
- **final_logit_softcapping 30** 落地（tanh 单调不改 argmax——乱码变化
  说明 logits 存在爆炸/NaN，softcap 后的平坦区被采样命中）
- **TOUKA_DEBUG_LOGITS** env 开关（打印 logit min/max/absmax）——下次
  会话一次即可确认爆炸源头
- 判定 N/A：message gates（官方量化版权重不含 gate 模块——裸 3 passes
  即官方行为）、l18_memory（tree-attention 投机解码加速结构 +
  bypass_l18_on_effort0=true）
- **embed scale 确认已正确实现**（per-row fp32 @ scales_offset）
- **层映射确认已正确**（core 6..17 ×3 = 48 execs）

### 运维教训（新增）
- exec shell 是 dash：无 `source`；单引号 bash -c 丢失外层变量
- pkill -f 的目标串若出现在自身命令行（如 `build/src/touka serve`）会
  自杀——改用 pgrep PID 列表 + kill
- exec 通道在 VM 高负载（H2D/编译）时碎片化严重——诊断数据应走
  HTTP 通道（/v1/debug 端点）而非 exec 输出
- VM 实际寿命 65-75 分钟，H2D/编译各占一段——单会话调试预算极紧

### 下轮优先
1. `/v1/debug` HTTP 诊断端点（logits/hidden 统计，绕过 exec 通道）
2. 用 logits 统计定位爆炸层（TOUKA_DEBUG_LOGITS 已就绪）
3. rel_pos_bias 接线（20 线性层的打分偏置）

## 2026-12-12：诊断基建完成 + MoE 数学全验证

### 里程碑
- **/v1/debug HTTP 端点**：logits ±30（softcap 生效）、hidden_rms、step——
  诊断数据走 HTTP（exec 通道碎片化的解决方案 ✓）
- **scripts/t4_diag.py + t4_full.py**：单 exec 完整诊断（pull+rebuild+serve+
  infer+capture→/content/diag_out.json）
- **golden 对拍 ×3**：dn ht2 / dn ht3 / gu ht2 全部 **rel err 3.6% = int8 噪声**
  ——converter 的专家解码 + RHT 烘焙 **数学正确**

### 本轮修复
| # | bug | 影响 |
|---|-----|------|
| 1 | **k_moe_reduce_fp32 覆盖残差流**（`hidden[j]=acc`，官方 `h+=moe`） | token 状态被 MoE 输出抹掉 |
| 2 | **pre-norm ×2 重排残留**（旧 r1/r2 在新流程后又执行一遍） | 双重残差 |
| 3 | route_scale 8.0（官方 config） | MoE 贡献 1/8 |
| 4 | final_logit_softcapping 30 | 采样前缺压缩 |
| 5 | dbg_layers flag 未初始化 + /v1/debug 快照被 env 门控 | 诊断失明 |

### 当前量化状态（TOUKA_DEBUG_HIDDEN 曲线）
```
layer 0: rms 0.283  →  layer 1: 0.565  →  layer 2: 231（400×跳变）
→ 层 3-23 饱和 ~2600  →  16 步后 113k（跨步累积）
→ lm_head ±491465  →  softcap ±30  →  top token = 符号
```
两个 prompt 输出不同（输入响应 ✓）。爆炸从 layer 2（第一个 MoE 层）开始。

### 剩余根因（主干 attention 的精细机制缺失）
q_post 的 l2_clip(8.0) + log_scale、rel_pos_bias、K2V1 cache 语义、
sinks——这些在无专家基线中就缺失（"marine" 基线含同样缺陷），被
route_scale 8× 放大后成为 logits 爆炸的主因。

### 诊断基建（长效）
- /v1/debug + TOUKA_DEBUG_HIDDEN + pre-cap 统计：任何后续修改都能在
  一次会话内看到逐层数值效果
- scripts/t4_diag.py、t4_full.py、t4_rms3.py 进入 repo（exec 通道碎片化
  的稳定替代）

## 2026-12-12：决定性发现——runtime 块 Hadamard hook（rotate_at_runtime）

quantize.py `rotate_model` 的完整数学（此前完全缺失的一半）：
```
embed/lm_head: head = (E × (1+final_norm_w)) @ Q；E @ Q；final_norm 清零
每层 ln: g = 1 + ln.weight → fold 进下游 (W×g)@Q；ln 清零 → norm 变无参 RMS ✓（我们正确）
q/k/v: (W×g1)@Q ✓（我们正确）
o_proj / down_proj: Qᵀ @ W @ R + **runtime pre-hook x ↦ x@R**
  R = diag(signs) @ block_diag(Hadamard)，o: dim 3072/block 256/seed 1000+i
                              dn: dim 1152/block 512/seed i
  signs 来自 torch PRNG（C 不可复刻）→ scripts/gen_hadamard_signs.py 用真
  torch 生成 → converted/layer_hadamard_signs.bin → runtime kernel
```
**缺失 x@R 意味着 o_proj/down_proj 在错误基中工作**——`y = x·Rᵀ·Wᵀ·Q`，
逐层误差累积 = hidden 爆炸（rms 0.28→2620→113k）与符号乱码的主根因。

### 待办（下一会话，确定性工程）
1. VM 上跑 gen_hadamard_signs.py（需 torch + scipy；converter 顺带注册到
   split.json）
2. runtime：块 Hadamard kernel（256/512 块内 FWHT 或矩阵乘，signs 逐元素）
   接在 o gemv 输入（d_attn）与 dn gemv 输入（act）前
3. rel_pos_bias（rel_state/rel_post：rel_scale/proj/sink_w + log_scale）
4. sconv4/dyn_conv4（线性层 K/V 的因果卷积）——线性 attention 前处理
5. nvfp4 专家 + per-layer cold.bin 分页

## 2026-12-12（续）：runtime 块 Hadamard hook 全链落地（代码完成）

- plugin：`k_block_hadamard_sm`（共享内存 signed FWHT，per-block）+
  `k_moe_act_gauge`（MoE act 的 per-row gauge）+
  `touka_tensor_block_hadamard_dev` / `touka_tensor_moe_dn_gauge_dev` 导出
- forward：`converted/layer_hadamard_signs.bin` 加载（header JSON + signs），
  o 侧 hook（d_attn ← d_attn·R before o gemv）+ dn 侧注册（fused 前设置
  per-layer signs 指针，gateup/down 之间应用）
- 待验证：VM 上跑 gen_hadamard_signs.py（生成 signs 文件）→ t4_full 部署 →
  /v1/debug 的 hidden_rms 曲线（预期从 630 回落至正常量级）

## 2026-12-12（续 2）：官方信息流核心——block_states attention（未实现的最大缺口）

model.py `__call__` 的 q/k/v 输入并非简单 RMSNorm(h)：
```
q_in/k_in/v_in = norm(block_attn_res_fused(attn_in_q, block_states + [h]))
block_attn_res: RMSNorm(stack(block_states + [h])) → softmax(stack @ q.T/√H)
                → 加权求和  —— "Attention over the stacked block states"
（n_layers_per_attn_res_block = 6 —— 每 6 层一个状态块）
```
- `attention_input.query` 是学习的查询张量（层文件外，待定位）
- loop passes 时再叠加 message gates（本模型权重未含 → 退化路径 ✓）
- **未实现 = q/k/v 输入缺整个跨块信息通道** → 每层信息流与官方不同
  （这解释了"多语言词汇"的半随机状态：token 信息在但块间通信缺失）

### 下轮头号目标（按官方依赖序）
1. **block_states 维护**：每 6 层存残差快照（[6][H]）
2. **block_attn_res**：stack → RMSNorm → dot-attention → 加权和（纯 CPU/GPU 小算子）
3. **attention_input.query** 张量定位（luts/routers 之外的文件待 dump）
4. per-path norm 权重（q/k/v_in_ln——full 层三个不同 norm）
5. rel_state + sinks + K2V1 + log_scale（full 层）
6. sconv4（sliding 层 K/V 卷积）
7. route_scale 8 已修 ✓；softcap 30 已修 ✓；reduce 累加已修 ✓

## 2026-12-13：block_states + block_attn_res 全链实现（代码完成）

官方信息流核心落地（forward.c 重写，~250 行）：
- **block_states 生命周期**：每步重置 n_blocks=0；boundary 层（i%6==0）
  把进入层前的 hidden 快照 push 进 block_states_host[4]
- **block_attn_res1**（decode T=1）：rmsnorm(states) → softmax(dot(q,st)/√H)
  → 加权和 → 输出 RMSNorm(per-path 权重)
- **q/k/v 输入改造**：gemv 源从 d_norm 切到 scratch_qin/kin/vin
  （attn_in_q[0..2] 行 × states+[norm(h)]，输出 norm 复用 ln1_w 直至
  per-path qkv_ln 权重接线）
- **MoE 输入改造**：block_attn_res(mlp_in_q, states+[norm₂(h)], ln2_w)
- **final block attention**：层栈后、lm_head 前
  （final_norm 已被量化器 fold → 恒等）
- steering query 加载（attention_input/mlp_input/final_input .query，
  norms_fp32.safetensors 的 fp32）

### 待 T4 验证清单
1. steering.safetensors 下载（清单已含）→ converter 透传 + recast
2. gen_hadamard_signs.py（torch）→ signs 文件 → 块 Hadamard hook 生效
3. /v1/debug 曲线：hidden_rms 预期从 630 回落；/v1/debug 的 logits 统计
4. 输出质量（若 block_states+gauge 正确，预期连贯语言）

## 2026-12-13（续）：signs 生成修正 + hidden_rms 正常化

- **hidden_rms 0.7835**（stale residual block 修复后从 630/113k 回落正常 ✓✓）
- **signs 生成修正**：dn 侧 `block_hadamard(1152, 512)` 数学上不可构造
  （1152//512=2 → 1024 宽 block_diag）——结合 golden dn 对拍匹配（3.6%），
  **官方 dn 位流确认无 R fold → dn 无 hook**（plugin 的 dn gauge 保持 null）
- signs 生成器改为 o-only（3072/256，12 整块 ✓ seed 1000+i）
- t4_e2e/t4_patient：单 exec 全链（deploy 等待 → signs → pull → rebuild →
  serve → 推理 → 诊断），落盘 /content/final2.json、/content/e2e_g2.json

## 2026-12-13（终）：gauge 生效确认 + 残余问题定性

- **signs 头解析修复**（o_block 字段阻断 sscanf）→
  `block-Hadamard signs loaded (o=3072 dn=1152)` ✅
- **o 侧 gauge 真实生效**：hidden_rms 0.7927（gauge 正交 → 残差流稳定 ✓）
- 输出仍为符号乱码（两个 prompt 输出不同 = 输入响应 ✓）

### 定性：残差流健康，问题在 attention 打分的精细机制
爆炸已解（route_scale 8× 不再触发 NaN）。残余的符号乱码来自 attention
打分与官方的差异——缺失：rel_logits + sinks（每层的打分偏置与吸收项）、
log_scale（full 层 q 的位置缩放）、q_post 的 l2_clip、K2V1 两级检索语义。
这些是**信息质量**问题（非数值爆炸），需要 rel_state/rel_post 管线。

### 下一会话路线（docs/architecture-gap.md #11/#12）
1. rel_state/rel_post 管线（rel_scale/rel_proj/sink_w——steering 已就位）
2. decode_attention 的 rel_logits + sinks 融合（k8v4 kernel 扩展）
3. log_scale（log_scaling_alpha/n_floor，config 读取）
4. q_post l2_clip（q gemv 后）

## 2026-12-13（深夜）：FORMAT 定位收窄至 loader 的 map/sha/parse 层

诊断证据链（本轮）：
1. split.json JSON 层 **59 条全部 OK**（独立 span 的 C 分步验证——
   之前的 FAIL 是测试脚本自身变量复用 bug）
2. pre-cap logits ±491465（**lm_head gemv 正常**，hidden 113k 非零）
3. /v1/debug 的 logits 0.0 是**统计被 env 门控**（已修：无条件更新）
4. scan：26 个 safetensors 的 header/offsets/dtype 全合法
5. **FORMAT 无 LOGE 输出** → 错误在 parse_files_array 的 map/sha 段或
   parse_safetensors 的无 LOGE 分支

### 残余问题定性
- hidden 尺度健康（0.79 稳定，route_scale 8× 不再爆炸）
- 符号乱码 = attention 打分的精细机制缺失（rel/sinks/log_scale/clip——
  信息质量问题）
- repo_open FORMAT = loader 深层（下一会话：loader.c 加临时 LOGE 或
  repo_test 链接完整 loader 分步）

### 诊断工具链（scripts/，全部入库）
t4_diag/t4_full/t4_rms3/t4_patient/t4_e2e/t4_validate_all/verify_v3/
scan_st/t4_steps3——单 exec 全链，落盘 /content/*.json

## 2026-12-13（收敛）：kv_post 回退 + 爆炸源仍开放

- kv_post 的 host 往返实现引入 7e9 爆炸 → **回退**（l2_clip_row 移除，
  待 GPU 侧实现时 reintroduce）。回退后 dbg-hidden **仍 7e9** →
  **kv_post 非根因**（或与既有缺陷共因）
- hidden_rms 0.64（无 kv_post 的健康基线 ✓）
- **7e9 爆炸源候选**（均已在链上）：block_attn_res1 的 softmax 饱和、
  块 Hadamard hook 的 o 侧、MoE dn 的 gauge、o_gate

### 下轮：扩展 TOUKA_DEBUG_HIDDEN → k/v/attn/moe 各中间量的 RMS
一次运行即可定位 7e9 的注入点（与 hidden 曲线同机制，代码已熟）。

## 2026-12-20：中间量 instrumentation 完成（9 探针点）

TOUKA_DEBUG_HIDDEN 现在输出每层的完整中间量 RMS：
```
dbg-mid: layer N norm=… q=… k=… v=… attn=…        （①②③④⑤）
dbg-mid: layer N gate_attn=… o_out=…              （⑥⑦）
dbg-mid: layer N norm2=… (MoE input)              （⑧）
dbg-mid: layer N hidden_after_moe=…               （⑨）
dbg-hidden: layer N rms=…                         （层末残差流）
```
9 个探针覆盖：第一次 norm / q/k/v raw / attention / gate 后 attn / o 输出 /
第二次 norm（MoE 输入）/ MoE 后残差流。**一次运行即可定位 7e9 注入点**。

代码推送（ee6d3f5），T4 池深夜关闭——下次窗口第一个命令即出根因。

## 2026-12-13（深夜 2）：9 探针首战——尺度错位定位

第一次完整 dbg-mid 曲线（layer 0）：
```
norm=0.3317（健康）→ q/k/v gemv 输出 = 28220/29117/28239（~2000× 官方）
→ attn=2.8e14 → gate_attn=3e15 → o_out=2.3e19 → hidden 爆炸
→ norm2=0（第二次 norm 的输出全 0——ln2_w 也异常）
→ layer 1+ norm=0（残差被 o_out 的巨大值淹没后 norm 归零路径）
```
- **ln1_w 实测 = 1.49-2.43（mean 1.89）——非零**！官方 rotate_model 的
  fold+清零**未在此 repo 执行**（或仅部分执行）——之前假设"ln 已 fold"
  的推理作废
- q/k/v 的 2000× 尺度错位 = **packed scale 链或 norm×W 的相互作用**待查
  （W dequant ~20/权重 vs 官方 ~0.1）

### 下一会话
1. **q/k/v 投影的 dequant 尺度复核**：converter 的 row scale（amax/127）
   vs 官方 packed 的 scale 语义（row_scale × LUT）
2. **ln 权重语义**：实测 1.9 → runtime norm 必须乘（已接 ✓）——但官方
   rotate 版本语义（fold 后清零）下 packed 权重的对应关系需重新对拍
3. 9 探针曲线已可一轮一定位——诊断基建完全就绪

## 2026-12-20：Neutrino-2 部署 + T4 实测（最大 ctx + TPS 调优）

### 部署（fermion 0.3.30，按官方 quickstart）
`pip install -U fermion-research` → `fermion serve neutrino-2`（OpenAI 兼容 API
:8000/v1，4.8 GB 权重 + 130.1 MB 投机解码头自动下载 + SHA 校验）。

### Q4（compact 4-bit）最大总 ctx
**T4 15.6 GB 硬上限 = 650,240 tokens**（请求 900K 被运行时自动夹到 650,240，
GPU 12 GB 使用中）。doctor 公式：BF16 cache 231K / 4-bit 900K 理论值，
650K 为分配后的实际值。

### TPS 实测（T4，单流）
| 配置 | TPS |
|---|---:|
| 650K ctx 设定，空上下文 decode | **27.7** |
| 256K ctx，essay×3（effort=none） | 33.6 / 34.7 / 33.6 |
| 131K needle prefill（compact 4-bit） | 279 s（131,051 tok → 470 tok/s prefill）|
| needle 检索 @131K | **完全命中**（FERMION-256K-OK ✅）|
| GPU | 99-100% util（算力饱和）|

### 调优参数结论
- `--threads 2`：**使 draft 头加载失败**（serve 不绑定）——默认线程数即最优
- `--spec 4`：与 draft 头加载冲突（同上）——投机解码保持默认（auto）
- 其余可调项（`--parallel`/`--kv-blk-skip`）单流场景无收益
- **TPS 已在默认参数下最优**（33-35 tok/s @ 256K；GPU 99% 算力饱和）

### 已知行为
- prefill 无 prefix 缓存（同 prompt 重算 280 s）
- 650K ctx 下 120K prefill > 25 分钟（T4 算力极限——实用 prefill 建议 ≤131K）
- `--kv-dtype int8`（Q8）原生支持：131K 可行（~6 GB），256K 需 ≥14 GB（T4 不够）
