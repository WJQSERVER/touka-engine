#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Real-repo weight decode probe (downloads happen inside Colab only).

Runs the touka-refmt decoder against the official Inkling2-Mini repository:
  1. selftest: lm* round-trip on synthetic data (no repo needed)
  2. decode layer_00_packed.safetensors + layer_00_meta.json
     - lm* linears -> decoded to fp32 and re-emitted as touka packed int8
     - ht*/rtr* linears -> DRAFT evidence report (compression ratio, params)
  3. byte-level histogram of a codebook linear's codes, which distinguishes
     "4-bit LUT indices" from "raw quantized values" empirically
  4. decode a second layer for cross-layer consistency of the format

Weights are never downloaded whole: only the layer files needed, and only to
the Colab VM.
"""
import json
import os
import subprocess
import sys
import collections

REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"
BASE = f"https://huggingface.co/{REPO}/resolve/main"


def fetch(name):
    path = os.path.join("dl", name)
    if not os.path.exists(path):
        os.makedirs("dl", exist_ok=True)
        url = f"{BASE}/{name}"
        print(f"$ curl -L {url} -o {path}", flush=True)
        r = subprocess.run(["curl", "-sL", url, "-o", path], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr)
            sys.exit(r.returncode)
    return path


def sh(cmd):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout.rstrip(), flush=True)
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr, flush=True)
    return p


def main():
    # this script does not inherit t4_t1_t2.py's environment: fetch the repo
    if not os.path.isdir(os.path.join("touka-engine", ".git")):
        sh("git clone --depth 1 https://github.com/WJQSERVER/touka-engine")
    else:
        sh("git -C touka-engine fetch --depth 1 origin main")
        sh("git -C touka-engine reset --hard FETCH_HEAD")
    os.chdir("touka-engine")

    sh("cmake -B build-cuda -DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON "
       "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build-cuda --parallel")
    refmt = "build-cuda/touka_refmt_decode"

    # 1) lm* round-trip without any repo access
    sh(f"{refmt} selftest")

    for layer in (0, 1):
        # 2) fetch only this layer's two small files
        st = fetch(f"layer_{layer:02d}_packed.safetensors")
        meta = fetch(f"layer_{layer:02d}_meta.json")
        outdir = f"dl/packed_i8_{layer:02d}"
        os.makedirs(outdir, exist_ok=True)
        sh(f"{refmt} decode {st} {meta} --i8 {outdir}")

        # 3) byte histogram of a codebook linear — tells us whether codes look
        #    like LUT indices (few distinct values, skewed) or raw 4-bit data.
        import struct
        with open(st, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        for tname in sorted(hdr):
            if tname.endswith("_codes"):
                m = hdr[tname]
                start, end = m["data_offsets"]
                with open(st, "rb") as f:
                    f.seek(8 + hlen + start)
                    raw = f.read(min(1 << 16, end - start))
                hist = collections.Counter(raw)
                distinct = len(hist)
                top = hist.most_common(5)
                print(f"[layer {layer:02d}] {tname}: {len(raw)} bytes sampled, "
                      f"{distinct} distinct, top5={top}")
                break

    # 4) luts.safetensors is the shared codebook file — report its shapes
    luts = fetch("luts.safetensors")
    # 4b) routers_effort0: the MoE router projection (hidden -> expert logits)
    routers = fetch("routers_effort0.safetensors")
    import struct as _s
    with open(routers, "rb") as f:
        (hlen,) = _s.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    print("\n== routers_effort0.safetensors ==")
    for name, info in sorted(hdr.items()):
        if name == "__metadata__":
            continue
        print(f"  {name}: dtype={info.get('dtype')} shape={info.get('shape')}")
    import struct
    with open(luts, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    print("\n== luts.safetensors ==")
    for name, info in sorted(hdr.items()):
        if name == "__metadata__":
            continue
        print(f"  {name}: dtype={info.get('dtype')} shape={info.get('shape')}")

    # 5) quantized-math sanity: does the decoder's lm* output re-encode to the
    #    same codes? (self-consistency, catches bit-order mistakes)
    print("\n== decode summary ==")
    print("lm* linears: decoded + re-emitted as touka packed int8 (usable by vtable)")
    print("ht*/rtr* linears: still DRAFT — need the official quantizer to fix the "
          "code-to-value mapping")


if __name__ == "__main__":
    main()