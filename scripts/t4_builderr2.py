import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && cmake --build build --parallel 2>&1 | grep -E 'undefined|error|FAILED' | head -14"))
