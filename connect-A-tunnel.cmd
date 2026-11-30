@echo off
REM 打开到 A 服务器的隧道，然后用浏览器访问 http://127.0.0.1:18090
REM 关掉这个窗口 = 关闭隧道
REM 需要先设置环境变量 SF_REMOTE_PASSWORD（不要把密码写进本文件）
if "%SF_REMOTE_PASSWORD%"=="" (echo Set SF_REMOTE_PASSWORD first & exit /b 1)
"C:\Program Files\PuTTY\plink.exe" -ssh -batch -pw "%SF_REMOTE_PASSWORD%" -P 17348 ^
  -hostkey SHA256:6sBj5Bm3V+zlayoAtgH2/LgsyfYSatpQt8i1W4TwX2Q ^
  -L 18090:127.0.0.1:18090 root@ip.fz8.suanlix.cn -N
