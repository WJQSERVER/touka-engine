import json, struct, sys
import numpy as np

import os, subprocess
REPO = "/content/touka-engine"
if not os.path.isdir(f"{REPO}/ref/runtime_cuda"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ShinMegamiBoson/lookatmyquant", f"{REPO}/ref"],
                   check=True)
sys.path.insert(0, f"{REPO}/ref")
print("ref exists:", os.path.isdir(f"{REPO}/ref/runtime_cuda/inkling"), flush=True)
from runtime_cuda.inkling.formats import decode_trellis, effective_weight

dtmap = {"U32": np.uint32, "F16": np.float16, "F32": np.float32, "U8": np.uint8, "I8": np.int8}

def load_st(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for k, e in hdr.items():
            if k == "__metadata__": continue
            off = e["data_offsets"]
            f.seek(base + off[0])
            out[k] = np.frombuffer(f.read(off[1] - off[0]), dtype=np.uint8)
    return out

def to_dtype(arr, dt, shape):
    return arr.view(dtmap[dt]).reshape(shape)

st = load_st(f"{REPO}/repo/layer_00_packed.safetensors")
luts = load_st(f"{REPO}/repo/luts.safetensors")
ht3 = to_dtype(luts["ht3"], "F16", [1024, 2]).astype(np.float32)

# layer 0 kept dn ht3 experts: loc into dn_ht3 stack
sp = json.load(open(f"{REPO}/repo/split.json"))
kept = [e for e in sp["layers"][0]["experts"] if e.get("kept")]
ht3_loc = None
for e in kept:
    if e["dn"]["fid"] == 2:
        ht3_loc = e["dn"]["loc"]
        break
print("first ht3 dn loc:", ht3_loc)
# payload index = position of this expert among kept (payload order = kept order)
pay_idx = kept.index(e)
print("payload index:", pay_idx)

codes = to_dtype(st["dn_ht3_codes"], "U32", [10, 2304, 108])
scales = to_dtype(st["dn_ht3_scales"], "F16", [10, 2304])
signs = to_dtype(st["dn_signs_in"], "F16", (1152,)).astype(np.float32)

import torch
Q = decode_trellis(torch.from_numpy(codes[ht3_loc].copy()),
                   torch.from_numpy(scales[ht3_loc].copy()),
                   torch.from_numpy(ht3.copy()), n=1152, fmt="ht3")
W_off = effective_weight(Q, torch.from_numpy(signs.copy())).numpy()
print("official W (ht3):", W_off.shape, "absmax:", float(np.abs(W_off).max()))

I, H = 1152, 2304
with open(f"{REPO}/converted/experts_layer_00.bin", "rb") as f:
    pay = f.read(7981120 * (pay_idx + 1))[-7981120:]
h = struct.unpack("<10I", pay[:40])
dq = np.frombuffer(pay, dtype=np.int8, count=H*I, offset=h[6]).reshape(H, I).astype(np.float32)
ds = np.frombuffer(pay, dtype=np.float32, count=H, offset=h[9])
W_mine = dq * ds[:, None]
rel = np.abs(W_off - W_mine) / (np.abs(W_off) + 1e-9)
print("ht3 dn rel: mean %.4f median %.4f p95 %.4f | mine absmax %.5f off absmax %.5f" %
      (rel.mean(), np.median(rel), np.percentile(rel, 95), np.abs(W_mine).max(), np.abs(W_off).max()))
