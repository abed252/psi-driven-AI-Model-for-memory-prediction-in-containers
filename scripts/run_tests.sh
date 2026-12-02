#!/usr/bin/env bash
# Run the full test suite (unit + docker integration) inside the Linux VM.
# Unit tests only:  scripts/run_tests.sh --unit-only
set -euo pipefail
cd "$(dirname "$0")/.."
source "${PSI_VENV:-$HOME/psi-venv}/bin/activate"
if [[ "${1:-}" == "--unit-only" ]]; then
    exec python -m pytest -q -p no:cacheprovider -m "not docker"
fi
exec python -m pytest -q -p no:cacheprovider
