#!/usr/bin/env bash
# Official pi05_libero (JAX) -> openpi PyTorch float32 -> BF16 safetensors that FlashRT loads. Needs about 33 GB of disk.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"; S="$VLA_ROOT/server"; mkdir -p "$VLA_CKPTS"
export OPENPI_DATA_HOME="$VLA_CKPTS/openpi_cache" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python3 "$S/fetch_gcs.py" openpi-assets checkpoints/pi05_libero/ "$VLA_CKPTS/pi05_libero_jax"
"$OPENPI_PY" "$S/crc_check.py" openpi-assets checkpoints/pi05_libero/ "$VLA_CKPTS/pi05_libero_jax"
(cd "$OPENPI_DIR" && "$OPENPI_PY" examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$VLA_CKPTS/pi05_libero_jax" --config_name pi05_libero --output_path "$VLA_CKPTS/pi05_libero_pt32" --precision float32)
"$OPENPI_PY" "$S/split_ckpt.py" "$VLA_CKPTS/pi05_libero_pt32" "$VLA_CKPTS/pi05_libero_bf16"
cp "$VLA_CKPTS/pi05_libero_jax/assets/physical-intelligence/libero/norm_stats.json" "$VLA_CKPTS/pi05_libero_bf16/"
"$OPENPI_PY" -c "from openpi.shared import download; print(download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'}))"
echo CKPT_OK
