@echo off
set SF_PUTTY_DIR=C:\Program Files\PuTTY
cd /d D:\AI\Scoil3
D:\Users\zhengqm\AppData\Local\Programs\Python\Python311\python.exe -c "import os; print('SF_REMOTE_PASSWORD set:', bool(os.environ.get('SF_REMOTE_PASSWORD')))" > D:\AI\Scoil3\runner_env2.txt 2>&1

