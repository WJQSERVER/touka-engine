#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Local CUDA syntax gate: runs nvcc sm_75 -fsyntax-only in the same container
# image as .github/workflows/cuda-gate.yml. Catches kernel typos in seconds
# instead of waiting for a CI round trip (the plugin target links the whole TU,
# so unreferenced kernels still need to compile cleanly).
#
# Usage: scripts/cuda_syntax_check.sh
set -euo pipefail

cd "$(dirname "$0")/.."

image="nvidia/cuda:12.6.3-devel-ubuntu24.04"
echo "nvcc syntax check (sm_75) via $image"
# nvcc has no -fsyntax-only: compile to a throwaway object instead.
# Uses sudo when the caller is not in the docker group (seen on this host).
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
    docker_cmd=(sudo -n docker)
fi
"${docker_cmd[@]}" run --rm -v "$PWD":/w -w /w "$image" \
  nvcc -std=c++20 -Iinclude \
       --generate-code=arch=compute_75,code=[compute_75,sm_75] \
       -allow-unsupported-compiler -c plugins/cuda/touka_cuda.cu -o /tmp/touka_cuda.o
echo "nvcc syntax check: OK"