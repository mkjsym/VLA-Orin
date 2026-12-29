# source me: repository paths and board address
export VLA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$VLA_ROOT/config.env" ] && . "$VLA_ROOT/config.env"
export VLA_ENVS="${VLA_ENVS:-$VLA_ROOT/envs}" VLA_CKPTS="${VLA_CKPTS:-$VLA_ROOT/ckpts}" OPENPI_DIR="${OPENPI_DIR:-$VLA_ROOT/third_party/openpi}"
export UV="${UV:-$VLA_ENVS/uvboot/bin/uv}" OPENPI_PY="${OPENPI_PY:-$OPENPI_DIR/.venv/bin/python}"
ORIN_PORT="${ORIN_PORT:-8000}"; REMOTE_TOOLS="${REMOTE_TOOLS:-~/vla/tools}"
need_board(){ : "${ORIN_SSH:?set ORIN_SSH in config.env}" "${ORIN_HOST:?set ORIN_HOST in config.env}"; }
