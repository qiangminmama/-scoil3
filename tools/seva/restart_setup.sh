pkill -f /opt/wm/seva_setup.sh; pkill -f 'curl.*stable-virtual-camera'; sleep 1
rm -f /tmp/seva.tar.gz
pgrep -af 'seva_setup|curl' | grep -v pgrep || echo "old setup stopped"
