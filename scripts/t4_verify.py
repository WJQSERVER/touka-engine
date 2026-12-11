import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("strings check:")
print(sh("strings /content/touka-engine/build/src/touka | grep -c 'v1/debug' || echo 0"))
print("sse_server.c has route:", sh("grep -c 'v1/debug' /content/touka-engine/src/app/sse_server.c"))
print("cmd_serve has on_debug:", sh("grep -c 'on_debug' /content/touka-engine/src/app/cmd_serve.c"))
print("git status:", sh("cd /content/touka-engine && git log --oneline -1 && git status --short | head -3"))
print("build binary date:", sh("ls -la /content/touka-engine/build/src/touka"))
