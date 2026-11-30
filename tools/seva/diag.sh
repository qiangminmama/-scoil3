pgrep -af 'curl|seva_setup' | grep -v pgrep
ls -la /tmp/seva.tar.gz 2>&1
timeout 15 curl -sS -o /dev/null -w 'codeload: %{http_code} %{size_download}B %{time_total}s\n' -r 0-1000 https://codeload.github.com/Stability-AI/stable-virtual-camera/tar.gz/refs/heads/main 2>&1
timeout 15 curl -sS -o /dev/null -w 'gh-proxy: %{http_code} %{time_total}s\n' https://ghfast.top/https://github.com/Stability-AI/stable-virtual-camera/archive/refs/heads/main.tar.gz -r 0-1000 2>&1
timeout 15 curl -sS -o /dev/null -w 'pypi: %{http_code} %{time_total}s\n' https://pypi.org/simple/ 2>&1
timeout 15 curl -sS -o /dev/null -w 'tuna: %{http_code} %{time_total}s\n' https://pypi.tuna.tsinghua.edu.cn/simple/ 2>&1
/opt/wm/venv/bin/pip config list 2>&1
