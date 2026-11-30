import os
import runpy

os.environ["SF_PUTTY_DIR"] = r"C:\Program Files\PuTTY"
os.chdir(r"D:\AI\Scoil3")
runpy.run_module("app.runner", run_name="__main__")
