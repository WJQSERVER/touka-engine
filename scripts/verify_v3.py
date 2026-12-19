import json, os, hashlib

def verify(d):
    with open(f"{d}/split.json") as f:
        sp = json.load(f)
    files = sp["files"]
    print(f"declared: {len(files)}")
    bad = 0
    for e in files:
        p = os.path.join(d, e["path"])
        if not os.path.exists(p):
            print(f"  MISSING: {e['path']}")
            bad += 1
            continue
        sz = os.path.getsize(p)
        if sz != e["bytes"]:
            print(f"  SIZE MISMATCH: {e['path']} declared={e['bytes']} actual={sz}")
            bad += 1
            continue
        if "sha256" in e:
            h = hashlib.sha256()
            with open(p, "rb") as f2:
                for chunk in iter(lambda: f2.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != e["sha256"]:
                print(f"  SHA MISMATCH: {e['path']}")
                bad += 1
    print(f"bad: {bad}")
    # also: undeclared files that might confuse the loader
    declared = {e["path"] for e in files}
    extra = sorted(set(os.listdir(d)) - declared - {"split.json"})
    print("undeclared on disk:", extra)

verify("/content/touka-engine/converted")
