# 官方 lookatmyquant 代码分析报告（sm_75 移植参考）

> 来源：`ref/lookatmyquant`（runtime_cuda/inkling + runtime_cuda/inkling_cuda）
> 分析：subagent 深度分析，2026-12-06
> 本文档为 `docs/model-format.md` §5.3 的校准补充。

## 1. 量化格式精确规范（从代码确认）

### 1.1 格式参数表

| fmt | k (bit/wt) | g (wt/state) | K (LUT) | hash_mult | hash? |
|-----|-----------|-------------|---------|-----------|-------|
| ht1 | 1 | 4 | 512 | 0x9E3779B1 | ✓ |
| ht2 | 2 | 4 | 512 | 0x9E3779B1 | ✓ |
| ht3 | 3 | 2 | 1024 | 0x9E3779B1 | ✓ |
| rtr1 | 1 | 1 | 4096 | 0 | ✗ |
| rtr2 | 2 | 1 | 4096 | 0 | ✗ |
| rtr3 | 3 | 1 | 4096 | 0 | ✗ |
| rtr4 | 4 | 1 | 4096 | 0 | ✗ |
| lm6 | 6 | 1 | 64 (levels) | — | — |
| lm8 | 8 | 1 | 256 (levels) | — | — |
| nvfp4 | 4 | 16/block | 16 (E2M1) | — | — |

### 1.2 Trellis 位流（ht*, rtr*）——**精确公式**

存储：per-row little-endian uint32 words，`wpr = n*k//32`。末尾追加一个零 word（越界读零）。

**位序**：MSB-first（第一组在高位，最后一组在低位）。对列组 `j`（`last = j+g-1`）：
```
bp = (n − 1 − last) × k        # bit 偏移
wi = bp >> 5                    # word index
off = bp & 31                   # bit offset in word
pair = w[wi] | (w[wi+1] << 32)  # 64-bit 跨 word 窗口
state = (pair >> off) & 4095    # 12-bit state
```

**rtr***：`idx = state`（直接 12-bit LUT 查询，`LUT[state, t]`）
**ht***：`idx = (state × 0x9E3779B1 mod 2³²) >> (32 − log2(K))`（斐波那契哈希）
  - ht1/ht2: shift=23（512 条目）
  - ht3: shift=22（1024 条目）
- g>1：同一 state 的 g 个位置分别取 `LUT[idx, 0..g-1]`

### 1.3 Lloyd-Max（lm6, lm8）——**精确公式**

- **lm8**：1 byte/index → `codes.reshape(m, n)` 直接
- **lm6**：4 index 打包在 **3 bytes**（18 bit 使用/24 bit 可用）：
  ```
  v = b0 | (b1 << 8) | (b2 << 16)
  idx[0..3] = v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63
  ```
- 值 = `levels[idx] × row_scale`

**注意**：lm* 是 **LSB-first**（与 trellis 的 MSB-first 不同）！

### 1.4 NVFP4（experts 专用）

- **E2M1 nibbles, low-nibble-first**：`[E, m, n/2]` uint8
- **E4M3 block scale**：每 16 个权重一个 scale byte，`[E, m, n/16]`
- **fp32 outer scale**：每 expert 一个
- 激活**不经过** Hadamard 旋转（与 trellis 不同）

### 1.5 signs_in / signs_out 语义

- **signs_in**：输入侧 RHT 的对角符号向量，`x × signs_in` 后做 RHT（所有 packed linear 无条件存在，F16 [n]）
- **signs_out**：输出侧 RHT 的符号，仅当 `meta.out_rot = true` 时存在（I8 [m]）
- **experts/lm_head**：只用 signs_in（输入旋转），无输出旋转（head 每个 b0..b7 块有独立 `b{kb}_signs_in`）
- 5 个 attention 投影（q/k/v/rel/o_gate）共享一次 `rht_in_stack` 但各有独立 signs_in
- **signs 不进入解码值 Q**——它们只出现在旋转矩阵 R_in/R_out 中（2026-12-06 从 packed_modules.py 确认）

### 1.6 RHT（Randomized Hadamard Transform）——**已实现（converter 烘焙）**

**数学**：
```
R_in = H @ diag(signs_in) / √n
rht_in(x) = x @ R_in.T = (x·signs_in) @ H / √n     # 输入旋转
rht_out(y) = y @ R_out = (y @ H) * signs_out / √m  # 输出旋转
W_eff = R_outᵀ @ Q @ R_in = diag(so)·H_m·Q·H_n·diag(si) / √(m·n)
```
H = A ⊗ B（Kronecker 积），因子搜索 = 从高位向下的**第一个**满足条件的 2^a·p 分解：
- n=2304 = 2⁵·72：Sylvester(32) ⊗ Paley(71)（阶 72；2⁸·9 不满足条件！）
- n=3072 = 2⁸·12：Sylvester(256) ⊗ Paley(11)
- n=1152 = 2⁴·72：Sylvester(16) ⊗ Paley(71)
- Paley(q)：χ(0)=0（对角由 +I 补足 1），核心 χ((j−i) mod q)，q≡3 (mod 4) 时**非对称**

**touka 实现决策（`6c06065`）**：在 converter 中把 RHT 烘焙进权重
（`W_eff = R_outᵀ Q R_in`，int8 重量化吸收旋转），forward 路径零改动、
42.6 tok/s 不变。理由：我们的 packed int8 已物化权重，烘焙无额外显存成本；
运行时 RHT 则需要新 CUDA kernel（FWHT + Kronecker）且每 token 多 ~120 次 launch。
int8 重量化误差（~0.4%）远小于 1-4 bit 码本误差，数值无损。

**实现要点**（tools/refmt_decode.c）：
- `hadamard_factors`：返回因子**维度**（2^a × p），非指数（曾因此全错）
- `kron_right/kron_left`：O(n²(a+b)) 分解乘法，比稠密 H 快 ~22×（Colab 2-vCPU 可行）
- selftest：因子级 + 全 H 正交性、kron-vs-naive、apply_rht vs 直接公式——16/16 PASS


**effective_weight = R_out^T @ Q @ R_in**（量化的 Q 在旋转基中，需乘 R 才得实际权重）

**CUDA 实现三条路径**：
1. n=2^p（256..8192）：CUDA FWHT，warp-shuffle 蝴蝶 + 共享内存 + 跨 warp 8-pt 寄存器 FWHT（~2µs/launch）
2. n=2^p 无 nvcc：Triton Stockham FWHT
3. 一般 n（1152/2304/3072）：Triton Kronecker kernel + tf32x3 tensor-core

### 1.7 多项式构造（Paley）

```
χ(a) = 1 if a is QR mod q, else −1
S[0,1:] = 1, S[1:,0] = −1, S[1:,1:] = χ[(i−j) mod q]
H = S + I  (维度 q+1)
```

## 2. CUDA 优化技术（参考实现中的关键技巧）

| 技术 | 参考实现 | touka 现状 | 可移植 |
|------|---------|-----------|--------|
| **T=2..4 register sharing** | 权重解码一次，T 个累加器 | ✗ | ✅ 高价值 |
| **MoE unique-expert grouping** | S≤8 simple kernel, S>8 grouped | ✗（top-8 唯一） | ✅ |
| **Split-K auto** | blocks < sms//2 && n≥1024 → SPLIT_K 1..16 | ✗ | ✅ |
| **Chunk-aligned decode** | CH×k 为 32 的倍数 → chunk 首在 word 边界 | ✗ | ✅ |
| **NW words once** | 每 chunk 2/4/5 uint32 words 一次加载 | ✗ | ✅ |
| **PTX matvec** | warp/row, 128 threads, 48 regs, `shfl.bfly` | 类似 | 参考 |
| **FWHT CUDA** | intra-thread + intra-warp shuffle + 8-pt cross-warp | ✗ | ⚠️ RHT 必需 |
| **lm6 特殊打包** | 3 bytes = 4×6-bit（非 MSB-first 位流） | ✗ | ⚠️ 修正 |
| **ht hash** | `(state × golden) >> shift` | ✗ | ⚠️ 修正 |
| **NVFP4** | E2M1 × E4M3 × outer（低 nibble first） | ✗ | 可后续 |

## 2a. 官方仓库张量布局（T4 实测，2026-12-06）

safetensors header dump 确认的实际组织方式（与早期假设的差异）：

| 项 | 实际布局 |
|---|---|
| **trellis LUT** | **全局** `luts.safetensors`（F16）：`ht2 [512,4]`、`ht3 [1024,2]`、`rtr2/3/4 [4096]`、`nvfp4_e2m1 [16]`、`nvfp4_e4m3 [256]`。层内**没有** `{tensor}_levels`（只有 lm* 层有） |
| **scales** | **全部 F16**（层/头/专家一致），F32 读入 = 垃圾值 |
| **signs_in** | F16：attention 投影每投影一个；专家按方向组共享（`dn_signs_in [1152]`、`gu_signs_in [2304]`） |
| **signs_out** | I8，仅 out_rot=true 的投影（层 0：v_proj、rel_pos_bias） |
| **层内 linears** | meta.json 的 `linears` 仅 6 个 attention 投影；专家在顶层 `experts` key |
| **专家张量** | 按（方向，格式）分组堆叠 U32：`dn_ht2 [46,2304,72]`（46 个 down 专家）、`dn_ht3 [10,2304,108]`、`gu_ht2 [56,2304,144]`；wpr 对应 n×k/32 |
| **head 块** | 混合格式：b0-b4 = lm8/lm6（F32 levels [256]/[64]），b5/b6/b7 = **rtr4/rtr3/rtr2**（无 levels，用全局 LUT） |
| **lm codes** | U8 byte-packed；trellis codes 是 U32 word 流 |
| **层 0 格式分布** | q/o/o_gate = rtr4，k = ht3（hash ✓），v = lm6（out_rot），rel_pos_bias = lm8（out_rot） |

## 3. touka-engine 差异清单

| # | 项 | touka 现状 | 官方正确做法 | 影响 |
|---|---|---|---|---|
| 1 | **RHT** | ❌ 完全缺失 | 所有 rtr/ht/lm 权重解码后需乘 R | **数值全错** |
| 2 | **ht hash** | ❌ 直接用 state | `(state × 0x9E3779B1) >> shift` | ht 路径 LUT 查错 |
| 3 | **lm6 打包** | ❌ MSB-first 位流 | 3-byte 分组、4-index LSB-first | lm6 权重全错 |
| 4 | **T=2..4 register sharing** | ✗ 每 token 独立解码 | 权重解码一次共享 | prefill TPS |
| 5 | **MoE unique-expert grouping** | ✗（top-8 已唯一） | S>8 时 grouped | 可选 |
| 6 | **Split-K auto** | ✗ | blocks < sm//2 && n≥1024 → split | 小 M 大 N |
| 7 | **FWHT CUDA** | ✗ | warp-shuffle + cross-warp 8-pt | RHT 加速 |

## 4. 优先行动

### P0：RHT 实现 — ✅ 已完成（`6c06065`，converter 烘焙方案）
- Hadamard 因子搜索 + Paley/Sylvester 构造（2304/3072/1152 正交性验证通过）
- Kronecker 分解乘法（kron_right/kron_left，~22× 提速）
- layer + head 解码器接线；signs 只在旋转矩阵中
- 待 Colab T4 验证：端到端输出应为真实 token（不再乱码）

### P1：ht hash 修正 — ✅ 已完成（`19f4d27`）
- 斐波那契哈希：`(state × 0x9E3779B1 mod 2³²) >> (32 − log2(K))`

### P2：lm6 打包修正 — ✅ 已完成（`19f4d27`）
- 3-byte 分组、4-index LSB-first 解码

### P3：T=2..4 register sharing — 待做（prefill TPS）
- decode 权重一次 → T 个累加器

### P4：Split-K auto — 待做（小 M 大 N 场景）
- blocks < sm//2 时启用

### P5：experts（cold.bin）RHT — 待做
- trellis 格式 expert 需在运行时解码路径中应用相同的 RHT 烘焙语义；
  nvfp4 expert 无旋转。当前 forward 的 expert 路径待确认后接入。

