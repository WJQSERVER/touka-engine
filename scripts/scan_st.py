import json, struct, os

def check(d):
    with open(f"{d}/split.json") as f:
        sp = json.load(f)
    for e in sp["files"]:
        if not e["path"].endswith(".safetensors"):
            continue
        p = os.path.join(d, e["path"])
        with open(p, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                print(f"{e['path']}: <8 bytes"); continue
            hlen = struct.unpack("<Q", raw)[0]
            if hlen == 0 or hlen + 8 > os.path.getsize(p):
                print(f"{e['path']}: bad hlen {hlen} (file {os.path.getsize(p)})"); continue
            try:
                hdr = json.loads(f.read(hlen))
            except Exception as ex:
                print(f"{e['path']}: header JSON error {ex}"); continue
            for name, te in hdr.items():
                if name == "__metadata__": continue
                off = te["data_offsets"]
                if off[1] < off[0]:
                    print(f"{e['path']} {name}: negative span {off}")
                if 8 + hlen + off[1] > os.path.getsize(p):
                    print(f"{e['path']} {name}: data beyond EOF ({8+hlen+off[1]} > {os.path.getsize(p)})")
                if te["dtype"] not in ("U8", "I8", "U32", "I32", "F16", "F32", "BF16"):
                    print(f"{e['path']} {name}: unknown dtype {te['dtype']}")
    print("scan done")

check("/content/touka-engine/converted")
