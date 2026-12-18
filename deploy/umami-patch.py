from pathlib import Path
import shutil, time

base = Path('/opt/scoil3-frontend')
stamp = time.strftime('%Y%m%d-%H%M%S')

compose = base / 'compose.yaml'
text = compose.read_text()
if '  umami:' not in text:
    block = '''  umami:
    image: umami-scoil3:latest
    restart: unless-stopped
    env_file:
      - ./umami.env
    environment:
      DATABASE_TYPE: postgresql
    depends_on:
      postgres:
        condition: service_healthy
    expose:
      - "3000"
    healthcheck:
      test: ["CMD", "node", "-e", "fetch('http://127.0.0.1:3000/analytics/api/heartbeat').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 30s
    logging:
      options: { max-size: "10m", max-file: "3" }

'''
    anchor = '  frontend:\n'
    if anchor not in text:
        raise SystemExit('compose anchor missing')
    text = text.replace(anchor, block + anchor, 1)
    shutil.copy2(compose, compose.with_name(f'compose.yaml.bak-umami-{stamp}'))
    compose.write_text(text)
    print('compose patched')

nginx = base / 'gateway' / 'default.conf.template'
text = nginx.read_text()
if 'location /analytics/' not in text:
    block = '''    location = /analytics {
        return 301 /analytics/;
    }

    location /analytics/ {
        set $umami "http://umami:3000";
        proxy_pass $umami;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_read_timeout 300s;
    }

'''
    anchor = '    location / {\n'
    if anchor not in text:
        raise SystemExit('nginx anchor missing')
    text = text.replace(anchor, block + anchor, 1)
    shutil.copy2(nginx, nginx.with_name(f'default.conf.template.bak-umami-{stamp}'))
    nginx.write_text(text)
    print('nginx patched')
