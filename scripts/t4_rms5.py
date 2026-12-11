import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("serve_rms.log exists:", sh("ls -la /content/serve_rms.log 2>/dev/null || echo none"))
print("TOUKA_DEBUG_HIDDEN in log:", sh("grep -ac 'DEBUG_HIDDEN' /content/serve_rms.log"))
print("last 8 lines:")
print(sh("tail -8 /content/serve_rms.log 2>/dev/null"))
print("env of serve proc:", sh("cat /proc/$(pgrep -f 'build/src/touka' | head -1)/environ 2>/dev/null | tr '\\0' '\\n' | grep TOUKA | head -4"))
