#!/usr/bin/env bash
# Reproduce the v2 OOM study end to end inside the Linux VM (see README).
# Long-running steps are resumable: re-running a psi-run batch skips the
# runs already recorded in data/raw/<dir>/progress_<config>.jsonl.
#
#   scripts/run_v2_pipeline.sh [collect|dataset|offline|closedloop|figures|all]
set -euo pipefail
cd "$(dirname "$0")/.."
source "${PSI_VENV:-$HOME/psi-venv}/bin/activate"
step="${1:-all}"

collect() {
    psi-validate-env
    scripts/record_host_env.sh > "artifacts/reports/host_env_$(date +%Y%m%d-%H%M%S).json"
    docker build -q -f docker/Dockerfile.workloads -t psi-workloads:latest .
    docker build -q -f docker/Dockerfile.loadgen -t psi-loadgen:latest .
    python scripts/gen_collection_configs.py
    psi-run --config configs/oom_feasibility_redis.yaml --data-dir data/raw/e0
    psi-feasibility --data-dir data/raw/e0 || true
    psi-run --config configs/collection_redis.yaml --data-dir data/raw/redis
    psi-run --config configs/collection_postgres.yaml --data-dir data/raw/postgres
    psi-run --config configs/collection_heldout_limit.yaml --data-dir data/raw/heldout
}

dataset() {
    psi-build-oom-dataset --raw-dir data/raw/redis --raw-dir data/raw/postgres \
        --raw-dir data/raw/heldout --out data/processed/oom_all
}

offline() {
    # Test splits are evaluated once, with every modeling choice frozen.
    psi-oom-experiment --dataset data/processed/oom_all --include-test
}

closedloop() {
    psi-oom-closed-loop --config configs/controller_oom.yaml
}

figures() {
    python -c "from pathlib import Path; from psi_memory.evaluation.oom_figures import make_all; \
print(make_all(Path('artifacts/metrics/oom'), Path('artifacts/plots/oom')))"
}

case "$step" in
    collect) collect ;;
    dataset) dataset ;;
    offline) offline ;;
    closedloop) closedloop ;;
    figures) figures ;;
    all) collect; dataset; offline; closedloop; figures ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
esac
