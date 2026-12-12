import json, struct

def dump(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    print(path.split("/")[-1], "(%d tensors):" % (len(hdr) - 1))
    for k, e in sorted(hdr.items()):
        if k == "__metadata__": continue
        print("  ", k, e["dtype"], e["shape"])

dump("/content/touka-engine/repo/routers_effort0.safetensors")
