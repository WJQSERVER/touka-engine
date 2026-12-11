import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# which log file did THIS serve write? find by mtime
print("recent logs:", sh("ls -lat /content/*.log | head -5"))
print("env check:", sh("cat /proc/$(pgrep -f 'build/src/touka' | head -1)/environ 2>/dev/null | tr '\\0' '\\n' | grep DEBUG"))
print("binary has dbg-hidden string:", sh("strings /content/touka-engine/build/src/touka | grep -c 'dbg-hidden'"))
print("binary mtime:", sh("ls -la /content/touka-engine/build/src/touka"))
print("git head:", sh("cd /content/touka-engine && git log --oneline -1"))
