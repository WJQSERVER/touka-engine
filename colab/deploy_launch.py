#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase A: launch the full deployment DETACHED on the VM (nohup), then exit.

Designed for Colab's unstable WebSocket: this script finishes in ~2 minutes
(only apt + repo clone + nohup launch), and the real work continues on the VM
even after this process ends. Phase B polls the progress log via `colab exec`.
"""
import os
import subprocess
import sys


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


LAUNCH_SH = r'''
cd /content/touka-engine
{
  echo "=== phase 1: LLVM $(date +%H:%M) ==="
  apt-get update -qq && apt-get install -y -qq ninja-build
  if [ ! -d /tmp/llvm23 ]; then
    wget -q https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.0/LLVM-23.1.0-Linux-X64.tar.xz -O /tmp/llvm.tar.xz
    mkdir -p /tmp/llvm23
    tar -xJf /tmp/llvm.tar.xz -C /tmp/llvm23 --strip-components=1
    rm -f /tmp/llvm.tar.xz
  fi
  export PATH=/tmp/llvm23/bin:$PATH
  clang-23 --version
  echo "=== phase 2: build $(date +%H:%M) ==="
  cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-23 -DCMAKE_BUILD_TYPE=Release -DTOUKA_WERROR=ON -DTOUKA_BUILD_CUDA=ON -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler
  cmake --build build --parallel
  echo "=== phase 3: weights $(date +%H:%M) ==="
  mkdir -p repo
  BASE=https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/resolve/main
  # HF throttles/drops long download bursts: retry + resume (-C -), and
  # verify each file landed non-trivially before moving on
  for f in manifest.json split.json luts.safetensors routers_effort0.safetensors embed_int8.bin head_packed.safetensors head_meta.json steering.safetensors l18_memory_ram.safetensors l18_memory_flash.bin tokenizer.json tokenizer_config.json; do
    curl -sS -L --retry 8 --retry-delay 5 -C - $BASE/$f -o repo/$f
  done
  for i in $(seq -w 0 23); do
    for f in layer_${i}_meta.json layer_${i}_packed.safetensors; do
      for try in 1 2 3 4; do
        curl -sS -L --retry 8 --retry-delay 5 -C - $BASE/$f -o repo/$f && \
          [ $(stat -c%s repo/$f) -gt 500 ] && break
        sleep 10
      done
    done
  done
  echo "=== phase 4: convert $(date +%H:%M) ==="
  build/touka_refmt_decode convert repo converted --skip-experts
  cp tokenizer.json converted/ 2>/dev/null || cp repo/tokenizer.json converted/
  echo "=== phase 5: serve + inference $(date +%H:%M) ==="
  export TOUKA_MODEL_DIR=/content/touka-engine/converted
  export TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so
  build/src/touka serve --port 18080 --model inkling2-mini > /content/serve.log 2>&1 &
  SERVE_PID=$!
  sleep 10
  echo "--- healthz ---"
  curl -s http://127.0.0.1:18080/healthz
  echo
  echo "--- models ---"
  curl -s http://127.0.0.1:18080/v1/models
  echo
  echo "--- inference (non-stream) ---"
  curl -s -X POST http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"inkling2-mini","stream":false,"max_tokens":8}'
  echo
  echo "--- inference (SSE) ---"
  curl -s -X POST http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"inkling2-mini","stream":true,"max_tokens":4}'
  echo
  echo "--- server log ---"
  tail -20 /content/serve.log
  echo "=== DEPLOYMENT DONE $(date +%H:%M) ==="
} > /content/deploy.log 2>&1
'''


def main():
    if not os.path.isdir(os.path.join("touka-engine", ".git")):
        sh("git clone --depth 1 https://github.com/WJQSERVER/touka-engine")
    else:
        sh("git -C touka-engine fetch --depth 1 origin main")
        sh("git -C touka-engine reset --hard FETCH_HEAD")
    os.chdir("touka-engine")

    sh("mkdir -p /content")
    with open("/content/full_deploy.sh", "w") as f:
        f.write(LAUNCH_SH)
    sh("chmod +x /content/full_deploy.sh")
    # nohup-detach: survives this process, this WS connection, everything
    sh("nohup /bin/bash /content/full_deploy.sh > /content/launch.log 2>&1 &")
    sh("sleep 2; head -3 /content/deploy.log 2>/dev/null || echo '(starting)'")
    print("\nLAUNCHED — poll /content/deploy.log via colab exec")


if __name__ == "__main__":
    main()