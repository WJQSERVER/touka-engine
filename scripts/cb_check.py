import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# python-side: replicate st_entry_cb over the lm_head header exactly,
# checking EVERY branch the C code can take
d = "/content/touka-engine/converted"
p = f"{d}/head_packed.safetensors"
with open(p, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr_bytes = f.read(hlen)
hdr = json.loads(hdr_bytes)
print("header len:", hlen, "tensors:", len(hdr))
print("raw header head:", hdr_bytes[:200])
MAX_TENSOR_NAME = 128
DTOK = {"U8","I8","U32","I32","F16","F32","BF16"}
bad = 0
for name, te in hdr.items():
    klen = len(name)
    if klen == 12 and name == "__metadata__":
        continue
    if klen == 0 or klen >= MAX_TENSOR_NAME:
        print(f"NAME LEN FAIL: {name} ({klen})")
        bad += 1
        continue
    if "\\" in name:
        print(f"ESCAPE FAIL: {name}")
        bad += 1
    dt = te["dtype"]
    if dt not in DTOK:
        print(f"DTYPE UNKNOWN: {name} {dt}")
        bad += 1
print("cb check:", "FAIL" if bad else "all OK")
