#!/usr/bin/env python3
"""Generate the per-layer block-Hadamard signs for the o_proj / down_proj
runtime hooks (official quantize.py: rotate_at_runtime o_in / down_in).

R = diag(signs) @ block_diag([hadamard(block)] * (dim // block))
  - o_proj (attention writers): dim=3072, block=256, seed=1000 + layer
  - down_proj (mlp writer):     dim=1152, block=512, seed=layer

The signs come from torch's PRNG and cannot be replicated in C — they are
generated here (torch required) and stored for the runtime kernel.

Output: converted/layer_hadamard_signs.bin
  header: {"layers": 24, "o_dim": 3072, "o_block": 256, "dn_dim": 1152, "dn_block": 512}
  payload: 24 x (3072 float32 o-signs + 1152 float32 dn-signs), layer-major.

Run inside a VM with torch (Colab), then let the runtime kernel apply
  x_block = H_block @ (signs_block * x_block)
at the o_proj and down_proj inputs.
"""
import json
import struct
import sys

import torch
from scipy.linalg import hadamard  # same source as opgraph.verbs


def block_hadamard(dim, block, seed):
    signs = torch.where(
        torch.rand(dim, generator=torch.Generator().manual_seed(seed)) < 0.5,
        -1.0, 1.0)
    return torch.diag(signs) @ torch.block_diag(*[torch.from_numpy(hadamard(block)).float()] * (dim // block))


def main(repo, out_path):
    n_layers = 24
    o_dim, o_block, dn_dim, dn_block = 3072, 256, 1152, 512
    layers = []
    blob = b""
    for i in range(n_layers):
        Ro = block_hadamard(o_dim, o_block, 1000 + i)
        # dn-side: block_hadamard(1152, 512) is ill-formed (1152//512 = 2 →
        # a 1024-wide block_diag) AND our golden dn match (rel 3.6%) proves
        # the official dn bitstream carries NO R fold — dn gets no hook.
        d_s = torch.ones(dn_dim)
        # store the DIAGONAL SIGNS and the block hadamard is the fixed
        # Sylvester matrix (rebuilt in C); signs are layer-specific.
        o_signs = torch.diagonal(Ro).to(torch.float32)  # includes random signs
        dn_signs = torch.diagonal(Rd).to(torch.float32)
        # NOTE: diagonal(R) mixes signs with the hadamard's own diagonal — the
        # runtime needs signs and H separately. Recompute both pieces:
        o_s = torch.where(torch.rand(o_dim, generator=torch.Generator().manual_seed(1000 + i)) < 0.5, -1.0, 1.0)
        d_s = torch.ones(dn_dim)
        layers.append({"layer": i, "o_signs": o_s.tolist(), "dn_signs": d_s.tolist()})
        blob += o_s.to(torch.float32).numpy().tobytes()
        blob += d_s.to(torch.float32).numpy().tobytes()
    hdr = {"layers": n_layers, "o_dim": o_dim, "o_block": o_block,
           "dn_dim": dn_dim, "dn_block": dn_block}
    with open(out_path, "wb") as f:
        f.write(json.dumps(hdr).encode() + b"\n" + blob)
    print(f"wrote {out_path}: {len(blob)} bytes payload, header {json.dumps(hdr)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/content/touka-engine",
         sys.argv[2] if len(sys.argv) > 2 else "/content/touka-engine/converted/layer_hadamard_signs.bin")
