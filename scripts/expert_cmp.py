import json, struct, sys

REPO = "/content/touka-engine"
sp = json.load(open(f"{REPO}/repo/split.json"))
for li in [0, 1, 2]:
    L = sp["layers"][li]
    kept = [e for e in L["experts"] if e.get("kept")]
    from collections import Counter
    gf = Counter(e["gu"]["fid"] for e in kept)
    df = Counter(e["dn"]["fid"] for e in kept)
    print(f"layer {li}: kept={len(kept)} gu_fids={dict(gf)} dn_fids={dict(df)}")

# payload stats: layer 0 vs 2 — int8 distribution + row scale stats
def payload_stats(path, label):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 7981120
    print(f"{label}: {n} payloads, file {len(data)//1048576} MiB")
    pay = data[:7981120]
    I, H = 1152, 2304
    gq = struct.unpack("<%db" % (I*H), pay[64:64+I*H])
    h = struct.unpack("<10I", pay[:40])
    ds = struct.unpack("<%df" % H, pay[h[9]:h[9]+H*4])
    gmin, gmax = min(gq), max(gq)
    gmean = sum(gq) / len(gq)
    dmin, dmax = min(ds), max(ds)
    dmean = sum(ds) / len(ds)
    print(f"  gate int8: min={gmin} max={gmax} mean={gmean:.2f}")
    print(f"  down scales: min={dmin:.6f} max={dmax:.6f} mean={dmean:.6f}")
    print(f"  gate all-zero: {gmin == 0 and gmax == 0}")

payload_stats(f"{REPO}/converted/experts_layer_00.bin", "layer 0")
payload_stats(f"{REPO}/converted/experts_layer_02.bin", "layer 2")
