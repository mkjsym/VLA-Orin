#!/usr/bin/env bash
set -euo pipefail
. ~/vla/env.sh; export CUDACXX=/usr/local/cuda/bin/nvcc
T=${1:-$VLA/src/FlashRT}; cd $T
cmake -B build_orin_sm87 -S . -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=87 -DFA2_ARCH_NATIVE_ONLY=ON -DFA2_HDIMS='96;128;256' -DFA2_DTYPES=bf16 -DPython3_EXECUTABLE=$VLA/venv/bin/python
time cmake --build build_orin_sm87 -j10
ls -la flash_rt/*.so || true; ls -la build_orin_sm87/*.so || true
echo BUILD_OK
