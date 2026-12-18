from pathlib import Path

p = Path('/opt/umami-src/Dockerfile')
s = p.read_text()
if 'NPM_CONFIG_REGISTRY' not in s:
    s = s.replace(
        'ARG PNPM_VERSION\n',
        'ARG PNPM_VERSION\nARG NPM_CONFIG_REGISTRY=https://registry.npmmirror.com\nENV NPM_CONFIG_REGISTRY=$NPM_CONFIG_REGISTRY\n',
    )
    p.write_text(s)
print('registry refs', s.count('NPM_CONFIG_REGISTRY'))
