#!/usr/bin/env bash
# usage: start_ref.sh CKPT PORT LOGDIR CORES     openpi JAX reference server on CPU cores CORES (for example 32-63); every request is saved to LOGDIR
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export OPENPI_DATA_HOME="$VLA_CKPTS/openpi_cache" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
cd "$VLA_ROOT"; exec taskset -c $4 "$OPENPI_PY" server/ref_server.py --ckpt $1 --port $2 --log-dir "$3"
