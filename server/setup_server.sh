#!/usr/bin/env bash
# Environments on the simulator machine: openpi (JAX, reference + checkpoint conversion), LIBERO (python 3.8), OSMesa (CPU rendering, needs conda).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"; mkdir -p "$VLA_ENVS"
[ -x "$UV" ] || { python3 -m venv "$VLA_ENVS/uvboot"; "$VLA_ENVS/uvboot/bin/pip" -q install uv; }
(cd "$OPENPI_DIR" && GIT_LFS_SKIP_SMUDGE=1 "$UV" sync)
[ -d "$VLA_ENVS/libero" ] || "$UV" venv --python 3.8 "$VLA_ENVS/libero"
export VIRTUAL_ENV="$VLA_ENVS/libero"
cd "$OPENPI_DIR"
"$UV" pip sync examples/libero/requirements.txt third_party/libero/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
"$UV" pip install -e packages/openpi-client
"$UV" pip install -e third_party/libero
[ -d "$VLA_ENVS/osmesa" ] || conda create -y -p "$VLA_ENVS/osmesa" -c conda-forge --override-channels "mesalib<25.1"
echo SERVER_OK
