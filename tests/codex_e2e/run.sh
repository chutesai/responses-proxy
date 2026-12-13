#!/usr/bin/env bash
# Codex CLI against a local build of the proxy, with the calc MCP server configured and the scripted
# mock backend behind the proxy; check.py then checks that Codex listed, called and answered the MCP
# tool. Needs docker. Builds the proxy image from this checkout's Dockerfile and a Codex image from
# npm (CODEX_VERSION, default 0.177.0).
#
# Usage: tests/codex_e2e/run.sh [OUT_DIR]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$(mktemp -d)}
CODEX_VERSION=${CODEX_VERSION:-0.177.0}
NAME=${NAME:-codex-e2e-$$}
PROMPT="Add 2 and 3 with the add tool of the calc MCP server, then reply with the sum."

mkdir -p "$OUT/work" "$OUT/home" "$OUT/proxy-logs"
chmod 777 "$OUT/work" "$OUT/home" "$OUT/proxy-logs"

echo "building the proxy from $ROOT"
docker build -q -t "$NAME-proxy" "$ROOT" >/dev/null
echo "building Codex $CODEX_VERSION"
docker build -q -t "$NAME-codex" - >/dev/null <<EOF
FROM node:24-bookworm
RUN npm install -g @openai/codex@$CODEX_VERSION
EOF

cleanup() {
  docker logs "$NAME-proxy" >"$OUT/proxy.log" 2>&1 || true
  docker rm -f "$NAME-mock" "$NAME-proxy" >/dev/null 2>&1 || true
  docker network rm "$NAME" >/dev/null 2>&1 || true
  docker rmi "$NAME-proxy" "$NAME-codex" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create "$NAME" >/dev/null
docker run -d --name "$NAME-mock" --network "$NAME" --network-alias mock \
  -v "$HERE:/e2e:ro" -v "$OUT/work:/work" -e RECORD=/work/backend-requests.jsonl \
  "$NAME-codex" python3 /e2e/mock_backend.py 9000 >/dev/null
docker run -d --name "$NAME-proxy" --network "$NAME" --network-alias proxy \
  -v "$OUT/proxy-logs:/app/logs" -e BACKEND_URL=http://mock:9000/v1/chat/completions \
  -e ENABLE_LOG_VOLUME=true -e LOG_DIR=/app/logs -e RUST_LOG=info \
  "$NAME-proxy" >/dev/null

docker run --rm --network "$NAME" --user 1000:1000 -v "$HERE:/e2e:ro" -v "$OUT/home:/home/codex" \
  -e HOME=/home/codex -e PROXY_API_KEY=test -e PROMPT="$PROMPT" -w /home/codex \
  "$NAME-codex" bash -c '
set -euo pipefail
mkdir -p ~/.codex
cat >~/.codex/config.toml <<TOML
model = "mock-model"
model_provider = "proxy"
web_search = "disabled"

[model_providers.proxy]
name = "proxy"
base_url = "http://proxy:8282/v1"
env_key = "PROXY_API_KEY"
wire_api = "responses"

[mcp_servers.calc]
command = "python3"
args = ["/e2e/calc_mcp.py"]
TOML
until curl -sf http://proxy:8282/health >/dev/null; do sleep 0.5; done
codex --version
codex mcp list
codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox "$PROMPT" \
  >/home/codex/codex-events.jsonl 2>/home/codex/codex-stderr.txt || echo "codex exec exited $?"
' | tee "$OUT/codex-setup.txt"

cp "$OUT/home/codex-events.jsonl" "$OUT/home/codex-stderr.txt" "$OUT/"
python3 "$HERE/check.py" "$OUT"
