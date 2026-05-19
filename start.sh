#!/bin/bash
# Start research-agent API on host Python (uses full system RAM, no OOM).
# Searxng still runs in Docker (it's lightweight). Run from repo root.
set -e
cd "$(dirname "$0")"

# Bring up Searxng if it's not already running.
if ! curl -sf -o /dev/null http://localhost:8080/; then
  echo "Starting Searxng container..."
  docker compose up -d searxng
  until curl -sf -o /dev/null http://localhost:8080/; do sleep 1; done
fi

# Already running? Don't double-start.
if [ -f /tmp/research-api.pid ] && kill -0 "$(cat /tmp/research-api.pid)" 2>/dev/null; then
  echo "API already running (pid $(cat /tmp/research-api.pid)) at http://localhost:8000"
  exit 0
fi

set -a
source .env
set +a

nohup .venv/bin/uvicorn research_agent.api.server:app \
  --host 0.0.0.0 --port 8000 > /tmp/research-api.log 2>&1 &
echo $! > /tmp/research-api.pid

until curl -sf -o /dev/null http://localhost:8000/docs 2>/dev/null; do sleep 1; done
echo "API ready at http://localhost:8000 (pid $(cat /tmp/research-api.pid))"
echo "Logs: tail -f /tmp/research-api.log"
