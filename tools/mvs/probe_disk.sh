# Read-only: where are the 41 GB? Walk the top of the tree, biggest first.
echo '== filesystem'
df -h / ; echo
echo '== top-level'
du -shx /* 2>/dev/null | sort -h | tail -16
echo
echo '== /root'
du -shx /root/* 2>/dev/null | sort -h | tail -12
echo
echo '== /opt/wm'
du -shx /opt/wm/* 2>/dev/null | sort -h | tail -12
echo
echo '== /opt (other)'
du -shx /opt/* 2>/dev/null | sort -h | tail -10
echo
echo '== /usr/local'
du -shx /usr/local/* 2>/dev/null | sort -h | tail -8
echo
echo '== where is the 1.5G inside /root/openMVS-2?'
du -shx /root/openMVS-2/* 2>/dev/null | sort -h | tail -8
du -shx /root/openMVS-2/build-linux/* 2>/dev/null | sort -h | tail -8
echo
echo '== biggest individual files on the box (>300 MB)'
find / -xdev -type f -size +300M -printf '%s\t%p\n' 2>/dev/null | sort -rn | head -20 \
  | awk -F'\t' '{printf "%6.1f GB  %s\n", $1/1073741824, $2}'
echo
echo '== deleted-but-held-open files (invisible to du)'
lsof -nP +L1 2>/dev/null | awk '$NF ~ /deleted|\(deleted\)/ || $5=="0"' | head -10
