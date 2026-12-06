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

- **signs_in**：输入侧 RHT 的对角符号向量，`x × signs_in` 后做 RHT
- **signs_out**：输出侧 RHT 的符号，仅当 `meta.out_rot = true` 时存在
- **experts/lm_head**：只用 signs_in（输入旋转），无输出旋转
- 5 个 attention 投影（q/k/v/rel/o_gate）共享一次 `rht_in_stack` 但各有独立 signs_in

### 1.6 RHT（Randomized Hadamard Transform）——**关键缺失**

**数学**：
```
R_in = H @ diag(signs_in) / √n
rht_in(x) = (H @ diag(signs_in) @ x) / √n     # 输入旋转
rht_out(y) = (H @ y) * signs_out / √m          # 输出旋转
```
H = A ⊗ B（Kronecker 积）：
- n=2304：分解为 Sylvester(2^8=256) ⊗ Paley(10)（p-1=9 非 prime≡3，试更小因子）
- n=3072：Sylvester(2^10=1024) ⊗ Paley(4)（p=3, p-1=2）
- n=1152：Sylvester(2^7=128) ⊗ Paley(10)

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

### P0：RHT 实现（数值正确性必需）
- Hadamard 矩阵分解（Sylvester/Paley for n=2304, 3072, 1152）
- CUDA FWHT kernel（warp-shuffle + 共享内存）
- forward_layer 中在每个 linear 的 gemv 前后调用 rht_in/rht_out

### P1：ht hash 修正
- 斐波那契哈希：`(state × 0x9E3779B1 mod 2³²) >> (32 − log2(K))`
- 1 行代码改动

### P2：lm6 打包修正
- 3-byte 分组解码（非 MSB-first 位流）

### P3：T=2..4 register sharing
- decode 权重一次 → T 个累加器

### P4：Split-K auto
- blocks < sm//2 时启用
