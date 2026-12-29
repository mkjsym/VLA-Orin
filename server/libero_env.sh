# source me: LIBERO python env with CPU (OSMesa) rendering
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$VLA_ENVS/libero_cfg}"
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]; then
  mkdir -p "$LIBERO_CONFIG_PATH"; L="$OPENPI_DIR/third_party/libero/libero"
  printf 'benchmark_root: %s\nbddl_files: %s\ninit_states: %s\ndatasets: %s\nassets: %s\n' "$L/libero" "$L/libero/bddl_files" "$L/libero/init_files" "$L/datasets" "$L/libero/assets" > "$LIBERO_CONFIG_PATH/config.yaml"
fi
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=
export LD_LIBRARY_PATH="$VLA_ENVS/osmesa/lib"
export PYTHONPATH="$OPENPI_DIR/third_party/libero"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export LPY="$VLA_ENVS/libero/bin/python"
