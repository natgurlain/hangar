#!/usr/bin/env bash
# Run hangar from a checkout: ./hangar.sh <command>. Needs Python 3.11+ (tomllib); no packages to install.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${HANGAR_PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in python3 python3.13 python3.12 python3.11; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then PY="$c"; break; fi
  done
fi
[[ -n "$PY" ]] || { echo "hangar needs Python 3.11+ (set HANGAR_PYTHON)"; exit 1; }
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m hangar "$@"
