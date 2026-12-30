#!/usr/bin/env bash
# The packaged-app end-to-end suite on this Mac, in one command.
#
# Usage: scripts/dev/mac_e2e.sh [--logs <folder>] [--keep] [group...]
#
# What it does, what it keeps and what it never touches: mac_e2e.py, beside
# this file (-I: nothing of the shell's PYTHON* variables reaches it).
set -euo pipefail
python312=$(command -v python3.12) || { echo "mac_e2e: python3.12 is not on PATH" >&2; exit 2; }
exec "$python312" -I "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/mac_e2e.py" "$@"
