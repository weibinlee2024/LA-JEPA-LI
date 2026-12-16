#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
MAGICK_HOME="${MAGICK_HOME:-$PWD/.deps/imagemagick6/usr}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"

if [ -d "$MAGICK_HOME" ]; then
  export MAGICK_HOME
  export MAGICK_CONFIGURE_PATH="${MAGICK_CONFIGURE_PATH:-$MAGICK_HOME/etc/ImageMagick-6}"
  export LD_LIBRARY_PATH="$MAGICK_HOME/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$PY" eval/libero_plus_eval.py "$@"
