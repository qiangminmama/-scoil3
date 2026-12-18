from pathlib import Path
import re, shutil, time

base = Path('/opt/scoil3-frontend')
stamp = time.strftime('%Y%m%d-%H%M%S')

compose = base / 'compose.yaml'
s = compose.read_text()
s = s.replace('image: umami-scoil3:latest', 'image: ghcr.io/umami-software/umami:postgresql-latest')
# healthcheck route: no BASE_PATH in official image
s = s.replace("http://127.0.0.1:3000/analytics/api/heartbeat", "http://127.0.0.1:3000/api/heartbeat")
# add nginx port 3001 once
if '3001:3001' not in s:
    s = s.replace('      - "443:443"', '      - "443:443"\n      - "3001:3001"', 1)
# make nginx start after umami
if '      - umami\n' not in s:
    s = s.replace('    depends_on:\n      - frontend\n      - backend\n', '    depends_on:\n      - frontend\n      - backend\n      - umami\n', 1)
shutil.copy2(compose, compose.with_name(f'compose.yaml.bak-umami2-{stamp}'))
compose.write_text(s)

nginx = base / 'gateway' / 'default.conf.template'
s = nginx.read_text()
start = s.find('    location = /analytics {')
end = s.find('    location / {', start)
if start != -1 and end != -1:
    s = s[:start] + s[end:]
# Remove any leftover analytics block
s = re.sub(r'    location /analytics/ \{.*?\n    \}\n\n', '', s, flags=re.S)
if 'listen 3001 ssl;' not in s:
    block = '''
server {
    listen 3001 ssl;
    http2 on;
    server_name scoil3.com;

    ssl_certificate     /etc/letsencrypt/live/scoil3.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/scoil3.com/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;

    location / {
        proxy_pass http://umami:3000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
    }
}
'''
    s = s.rstrip() + '\n' + block
shutil.copy2(nginx, nginx.with_name(f'default.conf.template.bak-umami2-{stamp}'))
nginx.write_text(s)
print('patched')
