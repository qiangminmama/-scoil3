from pathlib import Path

p = Path('/opt/umami-src/Dockerfile')
s = p.read_text()
if 'npm_config_registry' not in s:
    s = s.replace(
        'ARG NPM_CONFIG_REGISTRY=https://registry.npmmirror.com\nENV NPM_CONFIG_REGISTRY=$NPM_CONFIG_REGISTRY\n',
        'ARG NPM_CONFIG_REGISTRY=https://registry.npmmirror.com\nENV NPM_CONFIG_REGISTRY=$NPM_CONFIG_REGISTRY\nENV npm_config_registry=$NPM_CONFIG_REGISTRY\n',
    )
    p.write_text(s)
print('registry refs', s.count('npm_config_registry'))
