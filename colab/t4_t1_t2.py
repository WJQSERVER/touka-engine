#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""T1/T2 focused validation on Colab T4 — plugin-only, NO LLVM download.

t4_validate.py is the full gate (host build with clang-23 + ctest + ladders) and
spends ~2 GB of bandwidth and several minutes installing LLVM before it touches
a GPU. The int8/K8V4 checks added for T1/T2 only need nvcc and the plugin, so
this script exercises exactly those and nothing else.

Cost: one apt install, one nvcc build, three short GPU benchmarks.

Usage: colab run --gpu T4 --session touka-t4 --timeout 900 colab/t4_t1_t2.py
"""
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
    sh("nvcc --version | tail -2")
    sh("apt-get install -y -qq ninja-build 2>/dev/null || sudo apt-get install -y -qq ninja-build")

    sh("cmake -B build-cuda -G Ninja -DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON "
       "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build-cuda --parallel")

    plugin = "build-cuda/libtouka_cuda.so"

    # T1: packed int8 weights through the frozen vtable (IMMA prefill + DP4A decode)
    sh(f"build-cuda/touka_pack_test {plugin} 512 16 4096")
    sh(f"build-cuda/touka_pack_test {plugin} 1024 64 4096")

    # T1: real-geometry prefill (fp32 baseline still on the vtable path)
    sh(f"build-cuda/touka_gemm_bench {plugin} 1024 512 4096 20")

    # T2-1: K8V4 quantized paged attention, small then 128K capacity
    sh(f"build-cuda/touka_k8v4_test {plugin} 4096 8 128 16 5")
    sh(f"build-cuda/touka_k8v4_test {plugin} 131072 8 128 16 3")

    # Official-geometry adaptations: linear attention, FA-tiled global, MoE 128/top-8
    sh(f"build-cuda/touka_adapt_test {plugin}")

    # MoE with packed int8 weights (vtable dispatch) + traffic accounting
    sh(f"build-cuda/touka_moe_i8_test {plugin} 2304 1152 8 128")
    sh(f"build-cuda/touka_moe_i8_test {plugin} 512 1024 8 8")

    # Real-geometry int8 prefill GEMM (same vtable call; weights decide the path)
    sh(f"build-cuda/touka_gemm_bench {plugin} 1024 512 4096 20 0")
    sh(f"build-cuda/touka_gemm_bench {plugin} 1024 512 4096 20 1")

    # refmt decoder self-test on the host (no GPU, no repo)
    sh(f"build-cuda/touka_refmt_decode selftest")

    # END-TO-END TPS at official geometry (decode + prefill)
    sh(f"build-cuda/touka_tps_bench {plugin} 32 512")

    print("\nT1/T2 validation: DONE", flush=True)


if __name__ == "__main__":
    main()
