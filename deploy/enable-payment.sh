#!/usr/bin/env bash
# Enable real payments on the server (run from /opt/scoil3-frontend).
#
#   bash enable-payment.sh status
#   bash enable-payment.sh alipay <app_id> <app_private_key.pem> <alipay_public_key.pem> [seller_id]
#   bash enable-payment.sh stripe <secret_key> <webhook_secret>
#
# Keys are copied to /opt/scoil3-data/secrets (mounted into the backend as
# /data/secrets) and referenced from deploy.env by path, because PEM bodies do
# not survive docker's env-file parsing.
set -euo pipefail
cd "$(dirname "$0")"

ENV_FILE=deploy.env
SECRETS_HOST=/opt/scoil3-data/secrets
SECRETS_CT=/data/secrets
PUBLIC_BASE_URL=${SF_PUBLIC_BASE_URL:-https://www.scoil2.com}

set_env() {
  local key=$1 value=$2
  touch "$ENV_FILE"
  if grep -q "^${key}=" "$ENV_FILE"; then
    python3 - "$ENV_FILE" "$key" "$value" <<'PY'
import sys
path, key, value = sys.argv[1:4]
lines = open(path, encoding="utf-8").read().splitlines()
open(path, "w", encoding="utf-8").write(
    "\n".join(f"{key}={value}" if line.startswith(key + "=") else line for line in lines) + "\n")
PY
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}

install_key() {
  local src=$1 dest=$2
  install -d -m 750 "$SECRETS_HOST"
  python3 - "$src" "$dest" <<'PY'
import sys, textwrap
src, dest = sys.argv[1:3]
body = open(src, encoding="utf-8").read().strip()
if "-----BEGIN" not in body:
    kind = "PRIVATE KEY" if dest.endswith("app_key.pem") else "PUBLIC KEY"
    body = f"-----BEGIN {kind}-----\n{textwrap.fill(body, 64)}\n-----END {kind}-----"
open(dest, "w", encoding="utf-8").write(body + "\n")
PY
  chown 10001:10001 "$dest"
  chmod 640 "$dest"
}

show_provider() {
  curl -sk https://127.0.0.1/api/billing/plans \
    | python3 -c 'import sys,json;d=json.load(sys.stdin);print("provider",d["provider"],"configured",d["configured"])'
}

case "${1:-status}" in
  status)
    echo "--- deploy.env payment settings ---"
    grep -E '^(SF_PAYMENT_PROVIDER|SF_PUBLIC_BASE_URL|SF_ALIPAY_APP_ID|SF_ALIPAY_SELLER_ID|STRIPE_)' "$ENV_FILE" || true
    echo "--- live provider ---"
    show_provider
    ;;
  verify)
    # Place one throwaway order so the provider round-trip (signing, gateway
    # call) is exercised end to end. Prints only the fields that matter.
    client=$(python3 -c 'import uuid;print(uuid.uuid4())')
    curl -sk -X POST https://127.0.0.1/api/orders \
      -H 'Content-Type: application/json' -H "X-SF-Client: $client" \
      -d '{"plan":"starter"}' \
      | python3 -c 'import sys,json;d=json.load(sys.stdin);print({k:d.get(k) for k in ("id","provider","status","qr_code","pay_url","test")})'
    ;;
  alipay)
    APP_ID=${2:?app_id}; PRIV=${3:?private key file}; PUB=${4:?alipay public key file}; SELLER=${5:-}
    install_key "$PRIV" "$SECRETS_HOST/alipay_app_key.pem"
    install_key "$PUB" "$SECRETS_HOST/alipay_public_key.pem"
    set_env SF_PAYMENT_PROVIDER alipay
    set_env SF_ALIPAY_APP_ID "$APP_ID"
    set_env SF_ALIPAY_APP_PRIVATE_KEY "$SECRETS_CT/alipay_app_key.pem"
    set_env SF_ALIPAY_PUBLIC_KEY "$SECRETS_CT/alipay_public_key.pem"
    [ -n "$SELLER" ] && set_env SF_ALIPAY_SELLER_ID "$SELLER"
    set_env SF_PUBLIC_BASE_URL "$PUBLIC_BASE_URL"
    chmod 600 "$ENV_FILE"
    docker compose up -d backend
    sleep 5
    show_provider
    ;;
  stripe)
    SECRET=${2:?secret key}; HOOK=${3:?webhook secret}
    set_env SF_PAYMENT_PROVIDER stripe
    set_env STRIPE_SECRET_KEY "$SECRET"
    set_env STRIPE_WEBHOOK_SECRET "$HOOK"
    set_env SF_PUBLIC_BASE_URL "$PUBLIC_BASE_URL"
    chmod 600 "$ENV_FILE"
    docker compose up -d backend
    sleep 5
    show_provider
    ;;
  *)
    echo "usage: $0 status | alipay <app_id> <priv.pem> <alipay_pub.pem> [seller_id] | stripe <secret> <webhook_secret>" >&2
    exit 2
    ;;
esac
