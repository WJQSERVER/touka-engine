import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# run the golden script in a CLEAN python subprocess (the exec kernel caches
# cells and fails imports spuriously)
body = open("/dev/stdin").read() if False else None
runner = r'''
import subprocess
import urllib.request
src = urllib.request.urlopen("https://raw.githubusercontent.com/WJQSERVER/touka-engine/main/scripts/golden_ht3_v2.py").read().decode()
open("/tmp/g_run.py", "w").write(src)
r = subprocess.run(["python3", "/tmp/g_run.py"], capture_output=True, text=True)
print(r.stdout[-1200:])
print(r.stderr[-600:])
'''
open("/tmp/run_golden.py", "w").write(runner)
print(sh("python3 /tmp/run_golden.py 2>&1 | tail -8"))
