#!/usr/bin/env bash
set -euo pipefail
cd /opt/scoil3-frontend

PW=$(openssl rand -hex 24)
SECRET=$(openssl rand -hex 32)
DB_PW=$(grep -oP '^SF_POSTGRES_PASSWORD=\K.*' .env 2>/dev/null || true)

docker exec -e PGPASSWORD="$DB_PW" scoil3-frontend-postgres-1 \
  psql -U sf -d postgres -v ON_ERROR_STOP=1 <<SQL
DO \$do\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'umami') THEN
    CREATE ROLE umami LOGIN PASSWORD '$PW';
  ELSE
    ALTER ROLE umami WITH PASSWORD '$PW';
  END IF;
END
\$do\$;
SELECT 'CREATE DATABASE umami OWNER umami'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'umami')\gexec
SQL

umask 077
printf 'DATABASE_URL=postgresql://umami:%s@postgres:5432/umami\nAPP_SECRET=%s\nBASE_PATH=/analytics\n' "$PW" "$SECRET" > umami.env
chmod 600 umami.env
echo "umami.env written"
