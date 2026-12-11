import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# check what's actually on the VM
print("ref dir:", sh("ls -d /content/touka-engine/ref/runtime_cuda/inkling 2>/dev/null || echo MISSING"))
print("formats.py:", sh("ls -la /content/touka-engine/ref/runtime_cuda/inkling/formats.py 2>/dev/null | head -1"))
print("init files:", sh("ls /content/touka-engine/ref/runtime_cuda/inkling/__init__.py 2>/dev/null || echo 'no __init__.py'"))
print("sys.path test:", sh("cd /content/touka-engine && python3 -c \"import sys; sys.path.insert(0, '/content/touka-engine/ref'); import runtime_cuda.inkling.formats as m; print('import OK', m.__file__)\" 2>&1 | tail -2"))
