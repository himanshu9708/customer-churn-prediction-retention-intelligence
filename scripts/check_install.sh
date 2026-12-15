#!/bin/sh
# Start with a fresh project copy and fictional data. Never train over local models.
set -eu
cd "$(dirname "$0")/.."
mode=${1:-local}
case "$mode" in
    docker) docker info >/dev/null ;;
    local) ;;
    *) echo "Use local or docker"; exit 2 ;;
esac

work=$(mktemp -d)
root=$PWD
cleanup() {
    if [ "$mode" = docker ] && [ -f "$work/docker-compose.yml" ]; then
        (cd "$work" && docker compose down --remove-orphans) || true
    fi
    cd "$root"
    rm -rf "$work"
}
export COMPOSE_PROJECT_NAME="churncheck$$"
trap cleanup EXIT
cp -R src scripts dashboard api Dockerfile requirements.txt .dockerignore docker-compose.yml "$work/"
mkdir "$work/.streamlit"
cp .streamlit/config.toml "$work/.streamlit/"
cd "$work"
export OMP_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
if [ "$mode" = docker ]; then
    export API_PORT=0 DASHBOARD_PORT=0
    mkdir -p data/raw models docs/model_evaluation docs/retention reports logs
    docker compose build api
    API_KEY=$(docker compose run --rm --no-deps api python -c 'import secrets; print(secrets.token_urlsafe(32))')
    export API_KEY
    owner="$(id -u):$(id -g)"
    docker compose run --rm --user "$owner" train python scripts/demo_data.py
    docker compose run --rm --user "$owner" train
    docker compose up -d --wait --wait-timeout 180
    docker compose exec -T dashboard python -m scripts.check_app
else
    python scripts/setup_api_key.py
    python scripts/demo_data.py
    python scripts/run_pipeline.py
    python -m scripts.check_app
fi
