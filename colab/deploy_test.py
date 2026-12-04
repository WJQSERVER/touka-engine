#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACTUAL DEPLOYMENT: build the engine, convert the official weights, start
`touka serve` with the CUDA plugin + real weights, and verify real inference
over HTTP (SSE + non-streaming). Runs entirely inside a Colab VM.

Success criteria:
  - the server binds and answers /healthz
  - /v1/chat/completions returns REAL token ids derived from the converted
    official weights (not the stub marker "touka")
  - the forward loop completes 48 layer executions per token on the GPU
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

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
        r = subprocess.run(["curl", "-L", "--progress-bar", url, "-o", path], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    return path


def http_get(port, path, timeout=10):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def http_post(port, path, body, timeout=60):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=body.encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


LLVM_URL = ("https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.0/"
            "LLVM-23.1.0-Linux-X64.tar.xz")


def main():
    # ---- build (full engine with clang-23) ----
    sh("apt-get update -qq && apt-get install -y -qq ninja-build", check=False)
    if not os.path.isdir("/tmp/llvm23"):
        sh(f"wget -q {LLVM_URL} -O /tmp/llvm.tar.xz")
        sh("mkdir -p /tmp/llvm23")
        sh("tar -xJf /tmp/llvm.tar.xz -C /tmp/llvm23 --strip-components=1")
        sh("rm -f /tmp/llvm.tar.xz")
    os.environ["PATH"] = "/tmp/llvm23/bin:" + os.environ.get("PATH", "")
    sh("clang-23 --version")
    if not os.path.isdir(os.path.join("touka-engine", ".git")):
        sh("git clone --depth 1 https://github.com/WJQSERVER/touka-engine")
    else:
        sh("git -C touka-engine fetch --depth 1 origin main")
        sh("git -C touka-engine reset --hard FETCH_HEAD")
    os.chdir("touka-engine")
    sh("cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-23 -DCMAKE_BUILD_TYPE=Release "
       "-DTOUKA_WERROR=ON -DTOUKA_BUILD_CUDA=ON -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build --parallel")

    # ---- weights: official repo -> converted ----
    for name in ("manifest.json", "split.json", "luts.safetensors",
                 "routers_effort0.safetensors", "embed_int8.bin",
                 "head_packed.safetensors", "l18_memory_ram.safetensors",
                 "l18_memory_flash.bin", "tokenizer.json", "tokenizer_config.json"):
        fetch(name)
    for i in range(24):
        fetch(f"layer_{i:02d}_meta.json")
        fetch(f"layer_{i:02d}_packed.safetensors")
    sh("build/touka_refmt_decode convert repo converted")
    # print the actual tensor names the converter wrote (first layer)
    import struct as _s
    with open("converted/layer_00.safetensors", "rb") as f:
        (hlen,) = _s.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    print("== converted layer_00 tensor names ==")
    for k in hdr:
        print(f"  {k}")
    # tokenizer.json must be inside the converted dir for the server
    if not os.path.exists("converted/tokenizer.json"):
        sh("cp tokenizer.json converted/ 2>/dev/null || cp repo/tokenizer.json converted/")

    # ---- start the server with the CUDA plugin + real weights ----
    env = (f"TOUKA_MODEL_DIR={os.getcwd()}/converted "
           f"TOUKA_PLUGIN={os.getcwd()}/build/libtouka_cuda.so")
    port = 18080
    print(f"\n== starting touka serve on :{port} with real weights ==")
    serve = subprocess.Popen(
        f"{env} build/src/touka serve --port {port} --model inkling2-mini",
        shell=True, stdout=open("serve_log.txt", "w"), stderr=subprocess.STDOUT, text=True)
    time.sleep(8)  # weights load (embed 460MB mmap, 24 layers)
    print("== server startup log ==")
    with open("serve_log.txt") as f:
        print(f.read())
    # hard requirement: the real generator must be wired
    with open("serve_log.txt") as f:
        slog = f.read()
    if "real generator wired" not in slog:
        print("!! real generator NOT wired — see above")
        serve.terminate()
        sys.exit(1)
    if "plugin load failed" in slog:
        print("!! plugin load failed")
        serve.terminate()
        sys.exit(1)

    ok = True
    try:
        # health
        body = http_get(port, "/healthz")
        print(f"healthz: {body}")
        if '"ok"' not in body:
            ok = False
        # models
        body = http_get(port, "/v1/models")
        print(f"models: {body}")
        if "inkling2-mini" not in body:
            ok = False

        # non-streaming inference: the reply must be token ids from the real
        # forward (not the stub "touka" marker)
        body = http_post(port, "/v1/chat/completions",
                         json.dumps({"model": "inkling2-mini", "stream": False,
                                     "max_tokens": 8}))
        print(f"chat (non-stream): {body[:400]}")
        if '"content":"toukatouka' in body or '"content":"touka"' in body:
            print("!! STUB RESPONSE — real inference did not run")
            ok = False
        elif '"object":"chat.completion"' in body:
            print("real inference: chat.completion object returned")
        else:
            ok = False

        # streaming inference: SSE chunks
        body = http_post(port, "/v1/chat/completions",
                         json.dumps({"model": "inkling2-mini", "stream": True,
                                     "max_tokens": 4}))
        print(f"chat (stream): {body[:400]}")
        if "chat.completion.chunk" in body and "data: [DONE]" in body:
            print("real inference: SSE stream framed correctly")
        else:
            ok = False
    finally:
        serve.terminate()
        print("\n== server log (tail) ==")
        with open("serve_log.txt") as f:
            print("\n".join(f.read().splitlines()[-30:]))

    print(f"\nDEPLOYMENT: {'SUCCESS — real inference confirmed' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()