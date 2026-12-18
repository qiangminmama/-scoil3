#!/usr/bin/env bash
# One-shot deploy on the server (run from /opt/scoil3-frontend).
#
#   bash deploy.sh
#
# Steps: make sure .env holds a database password, start PostgreSQL, rebuild and
# restart backend/runner/frontend/nginx, then check health and the auth route.
# Nothing here prints secrets. The database starts empty; old jobs.sqlite is not
# imported.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ] || ! grep -q '^SF_POSTGRES_PASSWORD=.' .env; then
  umask 077
  printf 'SF_POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env
  echo "created .env with a new database password"
fi
chmod 600 .env

if [ ! -f deploy.env ]; then
  echo "deploy.env is missing; copy it from the local .env first" >&2
  exit 1
fi

docker compose up -d postgres
for _ in $(seq 1 30); do
  if docker compose exec -T postgres pg_isready -U sf -d scoil3 >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

docker compose up -d --build backend runner frontend nginx

echo "waiting for backend..."
ok=0
for _ in $(seq 1 30); do
  if curl -fsSL http://127.0.0.1/api/health >/dev/null 2>&1; then ok=1; break; fi
  sleep 2
done
if [ "$ok" != 1 ]; then
  echo "backend did not become healthy; recent logs:" >&2
  docker compose logs --tail=80 backend >&2
  exit 1
fi

code=$(curl -sL -o /dev/null -w '%{http_code}' http://127.0.0.1/api/auth/me)
echo "/api/health ok; /api/auth/me -> $code"
if [ "$code" != 200 ]; then
  echo "auth route not serving 200; check the backend logs" >&2
  exit 1
fi

# Clean URLs are served by the frontend container from dist/<route>.html.
# A 404 here means dist was not uploaded or nginx.conf was not refreshed.
for route in / /pricing /gallery /jobs /features /quickstart /models/hero.glb; do
  code=$(curl -sL -o /dev/null -w '%{http_code}' "http://127.0.0.1$route")
  echo "$route -> $code"
  if [ "$code" != 200 ]; then
    echo "frontend route $route is not serving 200; check frontend/dist and nginx logs" >&2
    docker compose logs --tail=40 frontend nginx >&2
    exit 1
  fi
done

cache=$(curl -sIL http://127.0.0.1/pricing | tr -d '\r' | awk -F': ' 'tolower($1)=="cache-control"{print $2; exit}')
if [ "$cache" != "no-cache" ]; then
  echo "prerendered HTML is missing Cache-Control: no-cache (got: ${cache:-none})" >&2
  exit 1
fi

if curl -fsSL http://127.0.0.1/api/jobs | grep -q 'remote_workspace'; then
  echo "/api/jobs still exposes remote_workspace" >&2
  exit 1
fi
echo "deploy finished"

