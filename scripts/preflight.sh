#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Fast local pre-flight before any Colab run.
#
# Colab T4 builds the plugin-only targets with the *system gcc* (not clang-23),
# so a C23 construct that clang accepts can still break the GPU run. This script
# compiles every plugin validation tool with both compilers and runs the nvcc
# sm_75 gate, in seconds. Catching it here costs nothing; catching it on T4 costs
# a Colab session and several minutes of quota.
#
# IMPORTANT: this script must never download model weights or repo files. Real
# model data (the Inkling2-Mini HF repo) is fetched only inside a Colab VM, via
# colab/refmt_probe.py. Local runs are compile/self-test only.
#
# Usage: scripts/preflight.sh
set -uo pipefail

cd "$(dirname "$0")/.."
fails=0

tools=(
    tools/imma_test.c
    tools/gemv_i8_bench.c
    tools/qkv_bench.c
    tools/attn_paged_bench.c
    tools/gemm_bench.c
    tools/pack_test.c
    tools/k8v4_test.c
)

echo "== C host tools: clang-23 =="
for f in "${tools[@]}"; do
    if clang-23 -std=c23 -O2 -Wall -Wextra -Werror -Iinclude -c "$f" -o /tmp/pf_clang.o 2>/tmp/pf_err; then
        echo "  ok   $f"
    else
        echo "  FAIL $f"
        head -5 /tmp/pf_err
        fails=$((fails + 1))
    fi
done

echo "== C host tools: gcc (Colab toolchain) =="
for f in "${tools[@]}"; do
    if gcc -std=c2x -O2 -Wall -Wextra -Werror -Iinclude -c "$f" -o /tmp/pf_gcc.o 2>/tmp/pf_err; then
        echo "  ok   $f"
    else
        echo "  FAIL $f"
        head -5 /tmp/pf_err
        fails=$((fails + 1))
    fi
done

echo "== CUDA plugin: nvcc sm_75 (docker) =="
image="nvidia/cuda:12.6.3-devel-ubuntu24.04"
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
    docker_cmd=(sudo -n docker)
fi
if "${docker_cmd[@]}" run --rm -v "$PWD":/w -w /w "$image" \
    nvcc -std=c++20 -Iinclude \
         --generate-code=arch=compute_75,code=[compute_75,sm_75] \
         -allow-unsupported-compiler -c plugins/cuda/touka_cuda.cu -o /tmp/touka_cuda.o \
    > /tmp/pf_nvcc.log 2>&1; then
    echo "  ok   plugins/cuda/touka_cuda.cu"
else
    echo "  FAIL plugins/cuda/touka_cuda.cu"
    grep -E 'error' /tmp/pf_nvcc.log | head -8
    fails=$((fails + 1))
fi

if [ "$fails" -ne 0 ]; then
    echo "preflight: $fails failure(s)"
    exit 1
fi
echo "preflight: OK"