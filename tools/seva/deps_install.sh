# Install SEVA runtime deps into the shared /opt/wm/venv without touching torch/numpy/etc.
# MODE=dry (default) only reports what pip would do.
P=/opt/wm/venv/bin/pip
# aliyun returns 403 from A; pypi.org times out. Tsinghua/Tencent/Huawei answer.
IDX="-i https://pypi.tuna.tsinghua.edu.cn/simple/"
PKGS="fire colorama open-clip-torch kornia"
# Pin everything already installed so pip cannot up/downgrade it.
/opt/wm/venv/bin/pip freeze 2>/dev/null | grep -vE '^-e|@' > /tmp/seva-constraints.txt
if [ "${MODE:-dry}" = dry ]; then
  timeout 240 $P install $IDX --dry-run -c /tmp/seva-constraints.txt $PKGS 2>&1 | tail -8
else
  timeout 900 $P install $IDX -c /tmp/seva-constraints.txt $PKGS 2>&1 | tail -6
fi
