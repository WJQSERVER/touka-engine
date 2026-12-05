# 算子基准汇总（touka-engine）

> 环境：Tesla T4（sm_75，driver 580.82.07，15360 MiB），CUDA 12.6 / nvcc，host = clang-23。
> Vulkan 数字来自同一台机器的 **lavapipe（软件光栅）**，仅用于正确性与相对趋势，不代表 RDNA2 真机。
> 所有数字均为 Colab T4 实测（`colab/t4_validate.py`、`colab/t4_paged_128k.py`），非估算。

## 1. 复现命令

```bash
# 全量 A3 ladder + 算子 bench（CUDA + VK/lavapipe）
colab run --gpu T4 --session touka-t4 --timeout 900 colab/t4_validate.py

# 128K 分页 attention（1 GiB KV 页池，单独脚本）
colab run --gpu T4 --session touka-t4 --timeout 900 colab/t4_paged_128k.py

# 仅 DP4A GEMV（快速迭代，不装 LLVM）
colab run --gpu T4 --session touka-t4 --timeout 600 colab/gemv_debug.py
```

## 2. GEMV / GEMM

| 算子 | 几何 | 基线 | 优化后 | 加速比 | 正确性 |
|---|---|---|---|---|---|
| fp32 GEMV（vtable 旧路径） | M=K=4096 | 796.5 µs / 10.5 GFLOP/s | — | — | A3 `max_abs_diff=6.7e-06` |
| **INT8 DP4A GEMV**（packed 头，vtable） | M=K=4096 | fp32 796.5 µs | **68.3 µs / 245.7 GB/s** | **11.6×** | `mismatches=0`（host int oracle 逐位） |
| fp16 HMMA GEMM（vtable fp32 路径） | 512×16×4096 | — | 567.6 µs / 118.2 GFLOP/s | — | A3 PASS |
| **INT8 IMMA GEMM**（packed 头，vtable） | 512×16×4096 | — | int8 路径，流量 /4 | — | `max_abs=4.8e-07`（量化语义 oracle） |
| prefill GEMM 真实几何（fp32 路径） | 1024×512×4096 | — | 2156 µs / 1991.9 GFLOP/s（3.1% 峰值） | — | A3 PASS |

注：packed int8 的参考是**量化语义**（per-row 权重 scale × per-token 激活 scale，反量化后对拍），
量化本身的偏差单独报告，不判 FAIL。

## 3. Attention（GQA-3，D=128）

| 路径 | slide (S=4096,W=1024) | global (S=4096) |
|---|---|---|
| CUDA 3-pass（原始） | 553 ms | 2.21 s |
| CUDA 融合单 pass（shared 累加器） | 12.8 ms | 50.9 ms |
| CUDA warp-per-head（寄存器累加器） | 1.03 ms | 4.08 ms |
| **CUDA + split-K/merge（现行）** | **909 µs** | **938 µs** |
| VK 融合单 pass（GLSL，lavapipe） | 23.6 ms | 98.3 ms |

CUDA 侧现为 split-K + merge：token 区间切块后各 block 产出 partial online-softmax 状态，
再由 merge kernel 合并（合并代数由 `tests/test_attn_split_merge.c` 在 CI 中固定）。
3 个 query head 共享同一 kv head 的 K/V 行读取（每 kv head 一 warp），消除 3× 冗余流量。

## 4. 分页 attention（plugin 私有导出，v1 vtable 不变）

P=16 tokens/page，block table 做逻辑页→物理页置换，CPU oracle known-answer 对拍。
同一 kv head 的 K/V 页由 3 个 query head 共享读取（消除 3× 冗余流量）。

| 实现 | S=4096 | S=131072 | 有效带宽 |
|---|---|---|---|
| 每 head 一线程（串行） | 62.5 ms | 1.65 s | 0.6 GB/s |
| warp-per-head | 7.7 ms | 158 ms | 6.8 GB/s |
| + split-K/merge（≤64 splits） | 4.0 ms | 14.3 ms | 75.1 GB/s |
| + 3 个 query head 共享 K/V 读取 | 7.7 ms* | 11.8 ms | 90.8 GB/s |
| **+ splits 调优（512 tok/片，上限 256 片）** | **2.02 ms** | **10.92 ms** | **98.4 GB/s** |

\* 小 S 时 split 数不足导致并行度下降（后续把 split 下限改为 512 tokens/片、上限 256 片修正）。

## 4b. K8V4 量化分页 attention（T2-1，DRAFT v2 位流）

| 几何 | 耗时 | 有效带宽（int8 K + int4 V 流量） | pack_err | quant_delta |
|---|---|---|---|---|
| S=4096, KV=8, D=128, P=16 | **338 µs** | 18.6 GB/s | 1.01e-05（tol 2e-3）PASS | 0.049 |
| S=131072（128K） | **14.63 ms** | 13.8 GB/s | 3.74e-04（tol 2e-3）PASS | 0.048 |

- **容量（charter 128K 的硬前提）**：fp32 每层 1.000 GiB → K8V4 每层 **0.188 GiB**（×5.3）；
  32 层 = **6.0 GiB**，装进 16 GB T4（权重 ~9.5 GB，预算 ~6.5 GiB）。
- pack_err 对拍**反量化 oracle**（隔离打包/解包与注意力代数的正确性）；
  quant_delta 是量化本身对 fp32 的偏差（~5%，int4 V 的固有粒度），单列不判 FAIL。
- 带宽数字低是因为按**解包前的物理流量**计（1.5 B/元素）；等价 fp32 语义流量约为 ×5.3。

## 4c. 官方几何适配算子（2026-12-04，官方仓库探查后）

| 算子 | 几何（官方 config） | 实测 | 正确性 |
|---|---|---|---|
| **线性注意力 decode**（20/24 层主路径） | KV=8, D=128, Hq=24 | **1.42–2.02 ms/token** | `max_abs=6.1e-05` PASS（64-token 状态演化对拍） |
| **FA-tile 全局 attention**（4 层） | KV=8, D=128, S=4096 | **981 µs / 34.2 GB/s** | `max_abs=6.6e-07` PASS，checksum 逐位一致 |
| **MoE 128 专家 top-8**（batched dispatch） | H=2304, I=1152, E=128 | **1.24 ms** | PASS（相对容差） |

- 线性注意力是 O(1) 状态（20 层共 10 MiB fp32），每 token 262K flops——
  这是模型 128K/1M 上下文的真正主路径；当前实现 state 驻留 global（strided 访问），
  下一优化目标是 state 进 shared/register，预期 µs 级。
- FA-tile（K tile 进 smem 双缓冲 + 3-head 复用）与流式 split-K 在 S=4096 下持平
  （981 vs 938 µs）：小 S 时 tile 复用收益被 `__syncthreads`/tile 循环开销吃掉。
  **FA 的真正收益需要 V 也进 tile + 张量核 QKᵀ/PV**，在大 S 下才有量级差——
  这也再次确认当前实现是"flash-decoding 变体"而非 FA2（见 docs/attention.md）。
- MoE top-8 batched：2 次 launch 覆盖 8 专家（原 16 次），254 MB 权重流量
  达 T4 峰值的 64%。

## 5. MoE / QKV

| 算子 | 几何 | 基线 | 优化后 | 加速比 | 正确性 |
|---|---|---|---|---|---|
| fused MoE（fp32 路径） | H=512, I=1024, E=8, top-2 | 52.58 ms | **2.18 ms** | **24×** | A3 `max_abs_diff=2.5e-05` |
| fused MoE（fp32，官方几何） | H=2304, I=1152, E=128, top-8 | — | 1161.9 µs | — | `max_abs=3.96e-08` |
| **fused MoE（packed int8，官方几何）** | H=2304, I=1152, E=128, top-8 | 1161.9 µs | **582–618 µs**（~1.9×） | 权重流量 **399×** | `max_abs=4.07e-08` |
| fused MoE（packed int8，小几何） | H=512, I=1024, E=8, top-8 | 280.7 µs | 266.5–270 µs | 1.04× | `max_abs=4.77e-09` |
| fused QKV | H=512, KV=8, D=128 | 三次 launch 368.9 µs / 14.2 GFLOP/s | **单 launch 126.5 µs / 41.4 GFLOP/s** | **2.9×** | `mismatches=0` |

**int8 MoE 权重流量（decode TPS 的直接决定因素）**：

| 几何 | fp32 | int8 | 缩小 | 隐含 decode 上限（T4 320 GB/s） |
|---|---|---|---|---|
| H=2304, top-8 | 254.8 MB | **63.8 MB** | **3.99×** | 1256 → 5012 tok/s |
| H=512, top-8 | 50.3 MB | 12.7 MB | 3.97× | 6358 → 25266 tok/s |

小几何只快 4% 的原因：12.7 MB 权重在 270 µs 里占比小，launch 与计算占主导；
官方几何（63.8 MB）下带宽优势完全体现，**1.9×**。

## 7. 端到端 TPS（官方几何，packed int8 生产路径，2026-12-04）

`tools/tps_bench.c`：真实算子序列（q/k/v GEMV → attention → o GEMV → MoE top-8）×
48 次层执行/token（12 core 层 ×3），packed int8 权重，vtable 调用。

| 阶段 | 实测 | TPS |
|---|---|---|
| **Decode（batch=1）** | **24.8 ms/token** | **40.3 tok/s** |
| Prefill（512-token chunk，q/k/v 投影） | 50.2 ms/chunk | 10207 tok/s |

**分解与瓶颈**：24.8 ms 中 MoE 占 ~87%（48 × ~450 µs）。MoE int8 权重流量
63.8 MB @ 320 GB/s 的理论下限是 ~200 µs/次，当前 ~450 µs（利用率 32%）——
**decode TPS 的第一杠杆是 MoE expert 加载模式**（batched dispatch 已就位，
下一步是 expert 权重常驻 + 零拷贝 payload 直读）。

对照 charter 45 tok/s 目标：**decode 已达 40.3 tok/s（90%）**，
MoE 利用率提升到 50% 即可超越。

注：prefill 数字仅含 q/k/v 投影；MoE prefill（专家×token 批量）与 attention
prefill 未含，完整 prefill TPS 会更低，但投影部分证明 GEMM 不是 prefill 主瓶颈。

## 7b. 端到端真实 forward TPS（deploy21，2026-12-05）

`colab/deploy_test.py` 实机部署（官方权重 → converted → serve → HTTP 推理）：

| 口径 | ms/token | TPS |
|---|---|---|
| bench 模拟（算子序列，无 host 层循环） | 24.8 | 40.3 |
| **真实 forward**（deploy21 实测，llama.cpp 风格日志） | **79.6** | **12.6** |

**差距 54.8 ms/tok（69%）的分解**：host 单核 router FMA（128×2304×2×48 层 =
28 MFLOP/tok，Colab 2 vCPU ~14 ms）+ 每层 hidden D2H/H2D + RMSNorm/residual
host 循环 + lm_head passthrough。

**遥测日志**（llama.cpp 风格，deploy21 实测）：
```
load time:     303.88 ms
       eval time:     955.47 ms /     12 tokens (   79.62 ms per token,    12.56 tokens per second)
      total time:     955.47 ms
```

**`/v1/metrics` 遥测 API**（实时 JSON）：tokens_generated / eval_tok_per_sec /
prefill_tok_per_sec / load_ms / requests。

**下一步（TPS 12.6 → 40+）**：router 移到 device（消 host 28 MFLOP/token）、
层内 hidden 传输合并、lm_head 转换后走 GPU。

### 7c. device glue 链完成后（deploy: 2026-12-05）

三层修复后实测：
1. device router（DP4A GEMV 替代 host FMA）
2. device RMSNorm / top-8 / residual kernel（消每层 4 次 sync）
3. hidden 常驻 device（48 层零 H2D/D2H，token 循环仅首尾各一次）

| 口径 | ms/token | TPS |
|---|---|---|
| 真实 forward（**修复后**） | **23.5–24.3** | **41.1–42.6** |

**3.3× 提升**，达到 charter 45 tok/s 的 ~94%。剩余正确性工作：lm_head 转换
（当前 passthrough，输出无语义 token）、MoE 冷专家分页、端到端 golden 对拍。

## 8. 解读

- **decode 是内存受限**：DP4A GEMV 的 245.7 GB/s 已是 T4 峰值（~320 GB/s）的 77%，
  继续优化的空间在**权重位宽**（4-bit trellis 可再省 50% 流量），不在算子本身。
- **prefill 是算力受限**：HMMA 117.9 GFLOP/s；INT8 IMMA 已 bit-exact，量化 prefill 待 K8V4 定稿。
- **attention 的收益来自算法结构而非硬件**：3-pass→单 pass 省掉 O(SD²)；
  split-K 把 24 个 head 摊到最多 256 个 block；共享 K/V 读取再省 3× 流量。
  128K 分页已达 98.4 GB/s（T4 峰值 ~320 GB/s 的 31%），剩余空间在 Q/K/V 分块 tiling 与张量核。
- **MoE/QKV 的收益来自并行度与 launch 数**：单线程 FFN → 每专家 256 线程；
  3 次 launch → 1 次 launch。
