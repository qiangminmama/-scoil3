from pathlib import Path

p = Path('/opt/umami-src/Dockerfile')
s = p.read_text()
if 'pnpm config set registry' not in s:
    s = s.replace(
        'RUN printf \'strictDepBuilds: false\\n\' >> pnpm-workspace.yaml',
        "RUN pnpm config set registry https://registry.npmmirror.com\nRUN printf 'strictDepBuilds: false\\n' >> pnpm-workspace.yaml",
    )
    p.write_text(s)
print('registry cmd', 'pnpm config set registry' in s)
