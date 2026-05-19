#!/bin/bash
# Stop the host-Python API. Leaves Searxng running (cheap; use
# `docker compose down` if you want everything off).
if [ -f /tmp/research-api.pid ]; then
  pid=$(cat /tmp/research-api.pid)
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" && echo "stopped api (pid $pid)"
  fi
  rm -f /tmp/research-api.pid
else
  pkill -f "uvicorn research_agent.api.server" && echo "stopped api"
fi
