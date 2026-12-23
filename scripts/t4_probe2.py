import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("dbg-mid in binary:", sh("strings /content/touka-engine/build/src/touka | grep -c 'dbg-mid'"))
print("dbg-mid in log:", sh("grep -ac 'dbg-mid' /content/serve_probe.log"))
print("serve proc:", sh("pgrep -a -f 'build/src/touka' | head -1"))
print("probe log mtime:", sh("ls -la /content/serve_probe.log | awk '{print $6,$7,$8}'"))
print("env DEBUG:", sh("cat /proc/$(pgrep -f 'build/src/touka' | head -1)/environ 2>/dev/null | tr '\\0' '\\n' | grep DEBUG_HIDDEN"))
print("git:", sh("cd /content/touka-engine && git log --oneline -1"))
