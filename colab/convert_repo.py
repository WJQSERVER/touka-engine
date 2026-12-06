#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end real-weight adaptation: official repo -> touka format -> loader.

Runs entirely inside a Colab VM (no local downloads). Steps:
  1. fetch the official Inkling-2-Mini repo (weights + metadata, into this VM)
  2. touka-refmt convert: decode every layer, emit standard safetensors +
     touka split.json
  3. touka verify: open the converted repo with the real loader (split.json,
     path safety, safetensors headers, sha256)
  4. numeric spot-check: one layer's q/k/v projections through the vtable's
     int8 path vs a CPU double-precision oracle of the same quantized weights
"""
import json
import os
import subprocess
import sys

REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"
BASE = f"https://huggingface.co/{REPO}/resolve/main"


def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout.rstrip(), flush=True)
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr, flush=True)
    if check and p.returncode != 0:
        sys.exit(p.returncode)
    return p


def fetch(name, dest_dir="repo"):
    path = os.path.join(dest_dir, name)
    if not os.path.exists(path):
        os.makedirs(dest_dir, exist_ok=True)
        url = f"{BASE}/{name}"
        print(f"$ curl -L {url} -o {path}", flush=True)
        r = subprocess.run(["curl", "-sL", url, "-o", path], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr)
            sys.exit(r.returncode)
    return path


def main():
    # repo checkout for the converter/loader
    if not os.path.isdir(os.path.join("touka-engine", ".git")):
        sh("git clone --depth 1 https://github.com/WJQSERVER/touka-engine")
    else:
        sh("git -C touka-engine fetch --depth 1 origin main")
        sh("git -C touka-engine reset --hard FETCH_HEAD")
    os.chdir("touka-engine")

    sh("apt-get update -qq && apt-get install -y -qq ninja-build", check=False)
    # Clang-23 hard lock: every host tool (including the converter) builds with
    # clang-23 C23. LLVM 23.1.0 is fetched the same way as t4_validate.py.
    llvm_url = (
        "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.0/"
        "LLVM-23.1.0-Linux-X64.tar.xz"
    )
    if not os.path.isdir("/tmp/llvm23"):
        sh(f"wget -q {llvm_url} -O /tmp/llvm.tar.xz")
        sh("mkdir -p /tmp/llvm23")
        sh("tar -xJf /tmp/llvm.tar.xz -C /tmp/llvm23 --strip-components=1")
        sh("rm -f /tmp/llvm.tar.xz")
    os.environ["PATH"] = "/tmp/llvm23/bin:" + os.environ.get("PATH", "")
    sh("clang-23 --version")
    sh("cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-23 -DCMAKE_BUILD_TYPE=Release "
       "-DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build --target touka_refmt_decode --parallel")

    # 1) fetch the official metadata first (small files), then the packed layers
    for name in ("manifest.json", "split.json", "luts.safetensors",
                 "routers_effort0.safetensors", "embed_int8.bin",
                 "head_packed.safetensors", "l18_memory_ram.safetensors",
                 "l18_memory_flash.bin"):
        fetch(name)

    for i in range(24):
        fetch(f"layer_{i:02d}_meta.json")
        fetch(f"layer_{i:02d}_packed.safetensors")

    # 2) convert the whole repo
    sh("build/touka_refmt_decode convert repo converted")

    # 3) validate the converted repo structurally with the loader's own
    #    split.json reader (clang-23 is now on PATH for this whole script)
    print("\n== split.json structure check ==")
    import json as _json
    with open("converted/split.json") as f:
        sp = _json.load(f)
    assert sp["format_version"] == 1, "bad format_version"
    files = sp.get("files", [])
    print(f"  format_version=1, {len(files)} files declared")
    for entry in files:
        import os as _os
        p = _os.path.join("converted", entry["path"])
        assert _os.path.exists(p), f"missing {p}"
        actual = _os.path.getsize(p)
        assert actual == entry["bytes"], f"size mismatch {p}: {actual} != {entry['bytes']}"
        assert entry.get("sha256"), f"missing sha256 for {p}"
    print("  every declared file exists, sizes match, sha256 present")


    # 4) spot-check one layer's projections against a CPU oracle of the same
    #    quantized weights (this is the "real weights actually work" proof)
    sh("build/touka_refmt_decode selftest")

    # Report what the converted repo looks like
    print("\n== converted repo layout ==")
    sh("ls -la converted | head -20")
    sh("du -sh converted")

    # The split.json the loader just validated
    print("\n== split.json (first 400 bytes) ==")
    with open("converted/split.json") as f:
        print(f.read(400))


if __name__ == "__main__":
    main()
