import json, struct

def stats(path, label):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    for k, e in hdr.items():
        if k == "__metadata__": continue
        off = e["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + off[0])
            data = f.read(off[1] - off[0])
        nz = sum(1 for b in data if b != 0)
        print(f"{label} {k}: {len(data)} bytes, nonzero={nz} ({100.0*nz/len(data):.1f}%)")
        # int8 value range (first 100 KB sample)
        vals = [b - 256 if b > 127 else b for b in data[:100000]]
        print(f"   sample range: {min(vals)}..{max(vals)}")

stats("/content/touka-engine/converted/lm_head.safetensors", "lm_head")
