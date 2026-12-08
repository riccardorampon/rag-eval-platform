#!/usr/bin/env bash
# Checks the dev environment. Runs every check, prints a fix for each failure, exits 1 if any failed.
set -u
cd "$(dirname "$0")/.."

failed=0
ok() { echo "✓ $1"; }
fail() {
	echo "✗ $1"
	echo "  fix: $2"
	failed=1
}

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
REQUIRED_MODELS="${REQUIRED_MODELS:-}"

for tool in docker uv node npm task; do
	if command -v "$tool" >/dev/null; then ok "$tool on PATH"; else fail "$tool not on PATH" "install $tool"; fi
done

if [ -f .env ]; then ok ".env present"; else fail ".env missing" "task setup (or cp .env.example .env)"; fi

if docker info >/dev/null 2>&1; then ok "Docker daemon running"; else fail "Docker daemon not running" "systemctl start docker"; fi

if docker compose exec -T db pg_isready >/dev/null 2>&1; then ok "db reachable"; else fail "db not reachable" "task db:up"; fi

if tags=$(curl -sf -m 5 "$OLLAMA_URL/api/tags"); then
	ok "Ollama reachable from host ($OLLAMA_URL)"
else
	tags=""
	fail "Ollama not reachable from host ($OLLAMA_URL)" "start Ollama: systemctl start ollama"
fi

# Runs in the worker container, so it tests the real Compose wiring (extra_hosts, OLLAMA_URL).
# First run builds the backend image.
if docker compose run --rm --no-deps worker python -c \
	"import os, urllib.request; urllib.request.urlopen(os.environ['OLLAMA_URL'] + '/api/tags', timeout=3)" >/dev/null 2>&1; then
	ok "Ollama reachable from containers"
else
	fail "Ollama not reachable from containers (listens on 127.0.0.1 only)" \
		'sudo systemctl edit ollama, add [Service] Environment="OLLAMA_HOST=0.0.0.0", then systemctl daemon-reload && systemctl restart ollama'
fi

if [ -z "$REQUIRED_MODELS" ]; then
	fail "REQUIRED_MODELS empty" "cp .env.example .env"
elif [ -z "$tags" ]; then
	fail "models: cannot check, Ollama unreachable from host" "fix the Ollama check above"
else
	for model in $REQUIRED_MODELS; do
		full="$model"
		[[ "$model" == *:* ]] || full="$model:latest" # /api/tags reports untagged names as :latest
		if grep -qF "\"name\":\"$full\"" <<<"$tags"; then ok "model $model"; else fail "model $model missing" "ollama pull $model"; fi
	done
fi

exit "$failed"
