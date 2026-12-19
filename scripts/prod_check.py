import json, struct, os

d = "/content/touka-engine/converted"
dtsz = {"U8": 1, "I8": 1, "U32": 4, "I32": 4, "F16": 2, "F32": 4, "BF16": 2}
with open(f"{d}/split.json") as f:
    sp = json.load(f)
for e in sp["files"]:
    if not e["path"].endswith(".safetensors"):
        continue
    p = os.path.join(d, e["path"])
    with open(p, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    for name, te in hdr.items():
        if name == "__metadata__":
            continue
        prod = 1
        for s in te["shape"]:
            prod *= s
        span = te["data_offsets"][1] - te["data_offsets"][0]
        if prod * dtsz[te["dtype"]] != span:
            print(f"MISMATCH {e['path']} {name}: prod×{dtsz[te['dtype']]}={prod*dtsz[te['dtype']]} != span {span}")
print("prod check done")
