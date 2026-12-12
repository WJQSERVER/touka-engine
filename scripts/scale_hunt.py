import json, struct

def dump(path):
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
    except Exception as ex:
        print(path.split("/")[-1], "ERR", ex)
        return
    try:
        meta = json.load(open(path.replace("luts.safetensors","layer_00_meta.json")))
        print("meta keys:", list(meta.keys()))
        for k, v in meta.items():
            if k != "linears" and k != "experts":
                print("  ", k, json.dumps(v)[:150])
    except Exception as ex:
        print("meta read err", ex)

dump("/content/touka-engine/repo/luts.safetensors")
