#!/usr/bin/env bash
set -euo pipefail
cd /opt/scoil3-frontend
PW=$(openssl rand -hex 24)
DB_PW=$(grep -oP '^SF_POSTGRES_PASSWORD=\K.*' .env 2>/dev/null || true)
docker exec -e PGPASSWORD="$DB_PW" scoil3-frontend-postgres-1 \
  psql -U sf -d postgres -v ON_ERROR_STOP=1 -c "CREATE ROLE umami LOGIN PASSWORD '$PW';"
docker exec -e PGPASSWORD="$DB_PW" scoil3-frontend-postgres-1 \
  psql -U sf -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE umami OWNER umami;"
python3 - "$PW" <<'PY'
from pathlib import Path
import sys
p=Path('/opt/scoil3-frontend/umami.env')
lines=[l for l in p.read_text().splitlines() if not l.startswith('DATABASE_URL=')]
lines.insert(0, 'DATABASE_URL=postgresql://umami:%s@postgres:5432/umami' % sys.argv[1])
p.write_text('\n'.join(lines)+'\n')
PY
chmod 600 umami.env
docker compose up -d --force-recreate umami >/dev/null
echo restarted
