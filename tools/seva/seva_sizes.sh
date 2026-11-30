echo '== hf tree'
timeout 25 curl -sS -w '\nHTTP %{http_code}\n' 'https://hf-mirror.com/api/models/stabilityai/stable-virtual-camera/tree/main' | head -c 3000; echo
echo '== github'
timeout 25 curl -sS -o /tmp/seva_pyproject.toml -w 'HTTP %{http_code}\n' https://raw.githubusercontent.com/Stability-AI/stable-virtual-camera/main/pyproject.toml
cat /tmp/seva_pyproject.toml 2>/dev/null | head -50
timeout 25 git ls-remote https://github.com/Stability-AI/stable-virtual-camera HEAD 2>&1 | head -2
