#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""touka-engine Phase 2 — Tesla T4 runtime validation (Colab free tier).

Usage (Colab notebook with a GPU runtime, Tesla T4):
    !git clone https://github.com/WJQSERVER/touka-engine
    %cd touka-engine
    !python3 colab/t4_validate.py

Or one-shot from a machine with the colab CLI (the 2 GB LLVM download and
the builds have long silent stretches — raise the silence timeout!):
    colab run --gpu T4 --timeout 600 colab/t4_validate.py

What it does:
  1. sanity-checks nvcc + GPU (T4 expected, sm_75)
  2. installs LLVM/Clang 23 (charter hard-lock) from the official release
  3. builds the C23 host + tests with clang-23, runs ctest
  4. builds libtouka_cuda.so with nvcc (plugin-only path, sm_75)
  5. probes the NVIDIA driver through the host, loads the plugin and runs
     the A3 consistency ladder (CUDA gemv vs CPU REFERENCE oracle) plus a
     decode-style baseline benchmark

Exit code 0 = all green (LADDER_RESULT pass=true).
"""

import json
import os
import platform
import re
import subprocess
import sys
import urllib.request

LLVM_VERSION = "23.1.0"
LLVM_URL = (
    f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{LLVM_VERSION}/"
    f"LLVM-{LLVM_VERSION}-Linux-X64.tar.xz"
)
REPO_URL = "https://github.com/WJQSERVER/touka-engine"
REPO_DIR = "touka-engine"


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        print(f"FAILED (exit {proc.returncode}): {cmd}", file=sys.stderr)
        sys.exit(proc.returncode)
    return proc


def main() -> int:
    print(f"== touka-engine T4 validation =="
          f" python={platform.python_version()} machine={platform.machine()}")

    # 0) `colab run` uploads only this script — clone the repo and chdir.
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        sh(f"git clone --depth 1 {REPO_URL} {REPO_DIR}")
    else:
        # Session reuse: always validate the latest main, not a stale checkout.
        sh("git -C " + REPO_DIR + " fetch --depth 1 origin main")
        sh("git -C " + REPO_DIR + " reset --hard FETCH_HEAD")
    os.chdir(REPO_DIR)

    # 1) environment sanity
    sh("nvidia-smi")
    sh("nvcc --version")

    # 2) build tooling (glslc/libvulkan-dev let the VK backend build with embedded SPIR-V;
    #    mesa-vulkan-drivers provides lavapipe — the T4 VM may have no NVIDIA Vulkan ICD)
    sh("sudo apt-get update -qq")
    sh("sudo apt-get install -y -qq ninja-build glslc libvulkan-dev vulkan-tools mesa-vulkan-drivers")
    # diagnostics: what does the loader actually see?
    sh("ldconfig -p | grep -E 'libcuda|libvulkan' || true")
    sh("ls /usr/share/vulkan/icd.d/ 2>/dev/null || true")
    sh("vulkaninfo --summary 2>&1 | head -40 || true")
    sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader || true")
    # best-effort: install the NVIDIA Vulkan ICD matching the driver (if packaged)
    drv = os.popen("nvidia-smi --query-gpu=driver_version --format=csv,noheader").read().strip()
    major = drv.split(".")[0] if drv else ""
    if major:
        sh(f"sudo apt-get install -y -qq libnvidia-glvk-{major} 2>&1 | tail -2 || true")
    if not os.path.isdir("/tmp/llvm23"):
        sh(f"wget -q {LLVM_URL} -O /tmp/llvm.tar.xz")
        sh("mkdir -p /tmp/llvm23")
        sh("tar -xJf /tmp/llvm.tar.xz -C /tmp/llvm23 --strip-components=1")
        sh("rm -f /tmp/llvm.tar.xz")
    os.environ["PATH"] = "/tmp/llvm23/bin:" + os.environ.get("PATH", "")
    sh("clang-23 --version")

    # 3) C23 host build + tests
    sh("cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-23 -DCMAKE_BUILD_TYPE=Release")
    sh("cmake --build build --parallel")
    sh("ctest --test-dir build --output-on-failure")

    # 4) CUDA plugin (sm_75) via nvcc — plugin-only, host stays CUDA-free
    sh("cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release "
       "-DTOUKA_PLUGIN_ONLY=ON -DTOUKA_BUILD_CUDA=ON "
       "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    sh("cmake --build build-cuda --target touka_cuda --parallel")

    plugin = "build-cuda/libtouka_cuda.so"
    if not os.path.exists(plugin):
        print(f"plugin missing: {plugin}", file=sys.stderr)
        return 1

    # 5) driver probe + plugin load check through the C23 host
    sh(f"build/src/touka backends {plugin}")

    # 5b) INT8 IMMA GEMM correctness (int8 x int8 -> int32 accumulate)
    sh("cmake --build build-cuda --target touka_imma_test touka_gemv_i8_bench touka_qkv_bench touka_gemm_bench touka_pack_test touka_k8v4_test --parallel")
    for dims in ("128 32 1024", "100 20 100", "512 16 4096"):
        sh(f"build-cuda/touka_imma_test {plugin} {dims}")
    sh(f"build-cuda/touka_gemv_i8_bench {plugin} 4096 4096 200")
    # 5c) fused QKV: one launch vs three separate GEMVs, both bit-exact
    sh(f"build-cuda/touka_qkv_bench {plugin} 512 8 128 100")
    # 5d) prefill GEMM at real geometry (the ladder's N=16 is GEMV-shaped)
    sh(f"build-cuda/touka_gemm_bench {plugin} 1024 512 4096 20")
    sh(f"build-cuda/touka_gemm_bench {plugin} 4096 128 4096 10")
    # 5e) packed int8 weights: vtable int8 dispatch (IMMA prefill + DP4A decode)
    sh(f"build-cuda/touka_pack_test {plugin} 512 16 4096")
    sh(f"build-cuda/touka_pack_test {plugin} 1024 64 4096")
    # 5f) K8V4 quantized paged attention (charter 128K prerequisite)
    sh(f"build-cuda/touka_k8v4_test {plugin} 4096 8 128 16 5")

    # 6) A3 ladder: CUDA gemv vs CPU REFERENCE oracle + baseline benchmark
    # 6) A3 ladder: every backend kernel vs the CPU REFERENCE oracle — CUDA (nvcc)
    proc = sh(f"build/src/touka ladder {plugin} all", check=False)
    results = [json.loads(m.group(1))
               for m in re.finditer(r"LADDER_RESULT (.*)", proc.stdout or "")]
    if not results:
        print("no LADDER_RESULT lines found", file=sys.stderr)
        return 1
    print(json.dumps(results, indent=2))
    if any(not r.get("pass") for r in results):
        print("A3 ladder FAILED (cuda)", file=sys.stderr)
        return 1

    # 7) A3 ladder: Vulkan backend (charter validation target for VK is T4/Turing)
    vk_proc = sh("build/src/touka ladder vk all", check=False)
    vk_results = [json.loads(m.group(1))
                  for m in re.finditer(r"LADDER_RESULT (.*)", vk_proc.stdout or "")]
    if vk_results:
        print(json.dumps(vk_results, indent=2))
        if any(not r.get("pass") and not r.get("skipped") for r in vk_results):
            print("A3 ladder FAILED (vulkan)", file=sys.stderr)
            return 1
        vk_status = f"VK OK ({sum(1 for r in vk_results if r.get('pass'))} pass / "
        vk_status += f"{sum(1 for r in vk_results if r.get('skipped'))} skipped)"
    else:
        vk_status = "VK SKIPPED (backend unavailable on this VM)"

    print(f"\nT4 validation: ALL GREEN ({len(results)} cuda ops; {vk_status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
