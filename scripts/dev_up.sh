#!/usr/bin/env bash
# Start Docker (if no daemon is running, e.g. in a cloud sandbox) and the Neo4j container, then wait until it answers.
# Safe to re-run. Clears a stale dockerd PID file only when no dockerd process exists.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! docker info >/dev/null 2>&1; then
  if ! pgrep -x dockerd >/dev/null; then rm -f /var/run/docker.pid /var/run/docker.sock; fi
  (dockerd >/tmp/dockerd.log 2>&1 &)
  for _ in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
fi
docker compose up -d neo4j
for _ in $(seq 1 90); do curl -s -m 3 localhost:7474 >/dev/null && break; sleep 2; done
sleep 8
echo "neo4j up"
