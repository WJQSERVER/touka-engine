#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fast DP4A GEMV-only debug run on Colab T4 (no LLVM install, plugin-only)."""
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
    sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    sh("cmake -B build-cuda -DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON "
       "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build-cuda --parallel")
    sh("build-cuda/touka_gemv_i8_bench build-cuda/libtouka_cuda.so 128 256 10")
    sh("build-cuda/touka_gemv_i8_bench build-cuda/libtouka_cuda.so 4096 4096 10")


if __name__ == "__main__":
    main()
