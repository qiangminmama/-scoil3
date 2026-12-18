from pathlib import Path

p = Path('/opt/umami-src/Dockerfile')
s = p.read_text()
if '--fetch-timeout' not in s:
    s = s.replace(
        'RUN pnpm install --frozen-lockfile',
        'RUN pnpm install --frozen-lockfile --fetch-timeout 600000 --network-concurrency 3',
        1,
    )
    p.write_text(s)
print('fetch timeout', '--fetch-timeout' in s)
