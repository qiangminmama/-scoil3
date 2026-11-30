for u in https://mirrors.aliyun.com/pypi/simple/fire/ https://pypi.tuna.tsinghua.edu.cn/simple/fire/ \
         https://mirrors.cloud.tencent.com/pypi/simple/fire/ https://repo.huaweicloud.com/repository/pypi/simple/fire/ \
         https://pypi.org/simple/fire/; do
  echo "$(curl -s -o /dev/null -m 15 -w '%{http_code} %{time_total}s' "$u") $u"
done
ls ~/.cache/pip 2>/dev/null | head; tail -3 /opt/wm/*.log 2>/dev/null | grep -i 'index\|mirror' | head
