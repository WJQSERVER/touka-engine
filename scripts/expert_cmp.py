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
    # first payload stats
    pay = data[:7981120]
    I, H = 1152, 2304
    gq = np.frombuffer(pay, dtype=np.int8, count=I*H, offset=64).astype(np.float32)
    h = struct.unpack("<10I", pay[:40])
    ds = np.frombuffer(pay, dtype=np.float32, count=H, offset=h[9])
    print(f"  gate int8: min={gq.min()} max={gq.max()} mean={gq.mean():.2f}")
    print(f"  down scales: min={ds.min():.6f} max={ds.max():.6f} mean={ds.mean():.6f}")
    # zero payload?
    print(f"  gate all-zero: {np.all(gq == 0)}")

payload_stats(f"{REPO}/converted/experts_layer_00.bin", "layer 0")
payload_stats(f"{REPO}/converted/experts_layer_02.bin", "layer 2")
