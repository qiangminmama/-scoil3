#!/usr/bin/env bash
# Point the backend at an authenticated SMTP relay (465 SMTPS / 587 STARTTLS).
# Usage: enable-email.sh <host> <port> <user> <from> [tls: auto|ssl|starttls|none]
# The password is read from /opt/scoil3-data/secrets/smtp_pass (never an argument).
set -euo pipefail
ROOT=/opt/scoil3-frontend
ENV_FILE="$ROOT/deploy.env"
SECRET=/opt/scoil3-data/secrets/smtp_pass
HOST="${1:?host}"; PORT="${2:?port}"; USER_NAME="${3:-}"; FROM="${4:?from}"; TLS="${5:-auto}"

[ -s "$SECRET" ] || { echo "missing $SECRET" >&2; exit 1; }
PASS=$(cat "$SECRET")

grep -v '^SF_SMTP_' "$ENV_FILE" > /tmp/deploy.env.tmp || true
{
  echo "SF_SMTP_HOST=$HOST"
  echo "SF_SMTP_PORT=$PORT"
  echo "SF_SMTP_TLS=$TLS"
  echo "SF_SMTP_FROM=$FROM"
  [ -n "$USER_NAME" ] && echo "SF_SMTP_USER=$USER_NAME"
  echo "SF_SMTP_PASS=$PASS"
} >> /tmp/deploy.env.tmp
chmod 600 /tmp/deploy.env.tmp
mv /tmp/deploy.env.tmp "$ENV_FILE"

cd "$ROOT"
docker compose up -d backend >/dev/null
sleep 6
curl -s https://127.0.0.1/api/auth/me -k | head -c 200; echo
