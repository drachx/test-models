#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec python3 "$SCRIPT_DIR/testlimit_matrix.py" \
  --sizes "32768,65536,131072,262144,400000,450000,524288,600000,700000,800000,900000,1000000,1100000" \
  --reqs "2,4,6,8,10" \
  --max-tokens 1024 \
  --timeout 300 \
  "$@"
