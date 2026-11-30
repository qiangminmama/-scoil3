@echo off
rem Runner pointed at the A server (RTX 3080, apt COLMAP 3.7 without CUDA).
rem Detached console window - survives the CLI session that started it.
set SF_PUTTY_DIR=C:\Program Files\PuTTY
set SF_REMOTE_HOST=ip.fz8.suanlix.cn
set SF_REMOTE_PORT=17348
set SF_REMOTE_USER=root
rem SF_REMOTE_PASSWORD must be set in the environment before running; never commit it.
if "%SF_REMOTE_PASSWORD%"=="" (echo Set SF_REMOTE_PASSWORD first & exit /b 1)
set SF_REMOTE_HOSTKEY=SHA256:6sBj5Bm3V+zlayoAtgH2/LgsyfYSatpQt8i1W4TwX2Q
set SF_COLMAP_GPU=0
cd /d D:\AI\Scoil3
D:\Users\zhengqm\AppData\Local\Programs\Python\Python311\python.exe -u -m app.runner --resume %1 >> D:\AI\Scoil3\data\runner_a.log 2>&1
