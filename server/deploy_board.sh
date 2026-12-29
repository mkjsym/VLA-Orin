#!/usr/bin/env bash
# usage: deploy_board.sh code|runtime|ckpt|ref ...    copies the parts to the board (all under ~/vla)
#   runtime  FlashRT and the CUTLASS headers at the pinned commits     code  board/ -> $REMOTE_TOOLS
#   ckpt     BF16 checkpoint and tokenizer                             ref   reference observations -> ~/vla/results/ref50, ref100
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"; need_board; T="$VLA_ROOT/third_party"; SSH="ssh -o BatchMode=yes"
for part in "$@"; do case $part in
 runtime)
  $SSH $ORIN_SSH 'mkdir -p ~/vla/src/FlashRT/third_party/cutlass'
  git -C "$T/FlashRT" archive HEAD | gzip -1 | $SSH $ORIN_SSH 'tar -xzf - -C ~/vla/src/FlashRT'
  tar -C "$T/cutlass" -czf - include tools LICENSE.txt | $SSH $ORIN_SSH 'tar -xzf - -C ~/vla/src/FlashRT/third_party/cutlass';;
 code)
  $SSH $ORIN_SSH "mkdir -p $REMOTE_TOOLS"
  tar -C "$VLA_ROOT/board" --exclude=__pycache__ -czf - . | $SSH $ORIN_SSH "tar -xzf - -C $REMOTE_TOOLS"
  $SSH $ORIN_SSH "cat > $REMOTE_TOOLS/msgpack_numpy.py" < "$OPENPI_DIR/packages/openpi-client/src/openpi_client/msgpack_numpy.py";;
 ckpt)
  $SSH $ORIN_SSH 'mkdir -p ~/vla/ckpts'; rsync -a --partial --inplace "$VLA_CKPTS/pi05_libero_bf16" $ORIN_SSH:vla/ckpts/
  rsync -a "$VLA_CKPTS/openpi_cache/big_vision/paligemma_tokenizer.model" $ORIN_SSH:vla/ckpts/;;
 ref)
  for k in ref50 ref100; do $SSH $ORIN_SSH "mkdir -p ~/vla/results/$k"; rsync -a --files-from="$VLA_ROOT/results/ref_obs/$k.txt" "$VLA_ROOT/results/ref_obs/" $ORIN_SSH:vla/results/$k/; done;;
 *) echo "unknown part: $part"; exit 1;;
esac; echo "deployed $part"; done
