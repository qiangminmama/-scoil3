#!/bin/sh
# Renew every lineage under certbot/conf (scoil3.com, scoil2.com, ...) via the
# running nginx webroot, then reload TLS. Renewal itself runs inside the
# certbot container, which has no docker CLI, so the reload happens here.
set -eu
docker run --rm \
  -v /opt/scoil3-frontend/certbot/conf:/etc/letsencrypt \
  -v /opt/scoil3-frontend/certbot/www:/var/www/certbot \
  certbot/certbot renew --webroot -w /var/www/certbot --quiet
docker compose -f /opt/scoil3-frontend/compose.yaml exec -T nginx nginx -s reload
