@echo off
if not defined SF_REMOTE_PASSWORD (
  echo SF_REMOTE_PASSWORD is required; set it in the runner environment.
  exit /b 1
)
set SF_PUTTY_DIR=C:\Program Files\PuTTY
cd /d D:\AI\Scoil3
D:\Users\zhengqm\AppData\Local\Programs\Python\Python311\python.exe -m app.runner >> D:\AI\Scoil3\data\runner-live.log 2>&1

