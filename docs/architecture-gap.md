# 架构差距蓝图：touka forward vs 官方 Inkling2 混合架构

> 来源：`ref/lookatmyquant/runtime_cuda/inkling/model.py` 的 `__call__`（层函数）
> 与 `rotate_model`（quantize.py）完整逆向。2026-12-12。
>
> 结论：官方模型**不是标准 transformer**——是「块状态 attention + 线性注意力 +
> 因果卷积 + MoE」的混合架构。当前 touka forward 是标准 transformer 近似，
> 在架构层存在系统性差距（非逐 bug 可修）。

## 官方单层流程（逐行）

```
输入 h、block_states（每 6 层的残差快照列表）、block_residual（块快照）

① q_in/k_in/v_in = block_attn_res(attn_in_q, block_states + [h], per-path ln)
   block_attn_res: RMSNorm(stack(query, blocks+h)) → softmax(stack @ q.T/√H)
                   → 加权和（"对状态块的 attention"）
   loop pass>0 时再过 message gates（本模型权重未含 → 退化）

② q/k/v/rel/gate = in_stage（5 个 packed matmul + RHT 前后处理）✓ 已实现

③ q = q_post(q_raw×q_scale)：l2_clip(8.0)；full 层再 log_scale(pos, α, n_floor)
   k/v：kv_conv_write（sconv4 静态卷积 / full 层 dyn_conv4 动态卷积）
        + kv_post：k=l2_clip、v=rms_norm → K2V1 量化写 cache
   rel：rel_state/rel_post（rel_scale、rel_proj、sink_w → rel_logits + sinks）

④ attn = attention(q, kv, rel, sinks)（K2V1 两级检索 / prefill slab）
   attn = gate_mul(attn, gate_raw)                    ✓ o_gate 已实现
   attn_out = conv(slot, 2, o_lin(attn), post_attn_conv)   ← 输出因果卷积 ✗

⑤ 块边界（每 6 层）：
   is_block_boundary: local_blocks = block_states + [block_residual]
                      residual = h_post = attn_out          ← 残差重置！
   否则: residual = h_post = block_residual + attn_out

⑥ h_mlp = block_attn_res(mlp_in_q, local_blocks + [h_post], post_attn_ln)
        ← MoE 输入也是块 attention（不是 norm(h)）✗ 当前实现错误

⑦ mlp_out = conv(slot, 3, moe(h_mlp), post_mlp_conv)        ← 输出卷积 ✗
⑧ return residual + mlp_out
```

## 差距清单（按依赖序）

| # | 机制 | 状态 | 依赖 |
|---|------|------|------|
| 1 | layernorm 权重（input/post ×24） | ✅ 已接线（norms_fp32） | — |
| 2 | route_scale 8 / softcap 30 / reduce 累加 / o_gate | ✅ 已修 | — |
| 3 | 块 Hadamard gauge（o/dn 输入 hook） | ✅ 代码完成，待 T4 验证 | signs 文件 |
| 4 | **block_states 维护 + 块边界语义** | ❌ | — |
| 5 | **block_attn_res 算子**（q/k/v 与 MoE 双用） | ❌ | #4, attention_input.query |
| 6 | attention_input.query / mlp_input.query 加载 | ❌ | steering 下载 ✅ |
| 7 | **post_attn_conv / post_mlp_conv**（每层输出因果卷积） | ❌ | conv 状态管理 |
| 8 | **sconv4**（sliding 层 K/V 静态卷积） | ❌ | conv 权重（层文件内嵌？待定位） |
| 9 | **dyn_conv4**（full 层 K/V 动态卷积） | ❌ | #8 基建 + k_dyn/v_dyn 权重 |
| 10 | **kv_post**（k clip + **v=rms_norm**） | ❌ | — |
| 11 | **rel_state/rel_post + sinks**（rel_scale/proj/sink_w） | ❌ | steering |
| 12 | **log_scale**（full 层 q/rel 位置缩放） | ❌ | log_scaling_alpha/n_floor（config） |
| 13 | K2V1 cache（1.5-bit KV 两级检索） | ❌（当前 KV 是 fp32 paged） | 大版本 |
| 14 | nvfp4 专家 + per-layer cold.bin 分页 | ❌ | P5b |
| 15 | final_logit_softcapping | ✅ | — |

## 权重来源速查

- `steering.safetensors`（**部署清单已补**）：所有 ln 权重、per-path norms、
  q/rel 的 norm.scale、rel_proj、sink_proj、attention_input/mlp_input.query、
  sconv/dyn conv 权重、post conv 权重、message gates
- 层文件：6 个 packed linears（q/k/v/rel/gate/o）+ 专家位流 ✓
- luts.safetensors：trellis LUT + nvfp4 表 ✓

## 实现顺序建议（下一大版本）

1. **数据**：steering 下载 + 透传（✅ 本次）→ VM 验证张量清单
2. **norms**：#1 ✓ → 全层 RMSNorm 带权重（✅ 已接）
3. **#4+#5+attn_in_q**：块状态机 + block_attn_res（信息流核心）
4. **#7 post convs**：cache.conv 状态机 + 两个卷积核
5. **#8/#9/#10**：K/V 前处理（sconv/dyn_conv/kv_post）
6. **#11/#12**：rel/sinks/log_scale（full 层 attention 质量）
7. **#13/#14**：K2V1 + cold 分页（性能与覆盖）
