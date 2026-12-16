#!/usr/bin/env bash
set -euo pipefail

exec python3 "$(dirname "$0")/testmaxs.py" \
  --n 30 \
  --c 8 \
  --max-tokens 256000 \
  "$@"
