import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# check the ln1_w values in norms_fp32 (official rotate_model zeroes them)
test = r'''
import json, struct
p = "/content/touka-engine/converted/norms_fp32.safetensors"
f = open(p, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
base = 8 + n
for k, e in hdr.items():
    if "input_layernorm" in k and "layers.0" in k:
        f.seek(base + e["data_offsets"][0])
        import numpy as np
        a = np.frombuffer(f.read(e["data_offsets"][1]-e["data_offsets"][0]), dtype=np.float32)
        print(k, "len", len(a), "min", a.min(), "max", a.max(), "mean", a.mean())
        break
'''
open("/tmp/ln_check.py","w").write(test)
print(sh("python3 /tmp/ln_check.py 2>&1 | tail -2"))
