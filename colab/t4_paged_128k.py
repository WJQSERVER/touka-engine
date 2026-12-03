#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""128K paged-attention validation on Colab T4 (plugin-only, no LLVM install)."""
import os
import subprocess
import sys

REPO = "touka-engine"
URL = "https://github.com/WJQSERVER/touka-engine"


def sh(cmd):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout.rstrip(), flush=True)
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr, flush=True)
    if p.returncode:
        sys.exit(p.returncode)


def main():
    if not os.path.isdir(os.path.join(REPO, ".git")):
        sh(f"git clone --depth 1 {URL} {REPO}")
    else:
        sh(f"git -C {REPO} fetch --depth 1 origin main")
        sh(f"git -C {REPO} reset --hard FETCH_HEAD")
    os.chdir(REPO)
    sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    sh("cmake -B build-cuda -DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON "
       "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build-cuda --parallel")
    plugin = "build-cuda/libtouka_cuda.so"
    bench = "build-cuda/touka_attn_paged_bench"
    # correctness smoke at 4K first (~32 MiB pools)
    sh(f"{bench} {plugin} 4096 8 128 16 3")
    # charter target: 128K context with paged KV (1 GiB pools)
    sh(f"{bench} {plugin} 131072 8 128 16 3")


if __name__ == "__main__":
    main()
