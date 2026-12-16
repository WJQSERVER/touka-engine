import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("== processes ==")
print(sh("pgrep -a -f 'refmt_decode|curl|full_deploy|build/src/touka' | head -5"))
print("== converted count ==")
print(sh("ls /content/touka-engine/converted/ 2>/dev/null | wc -l"))
print("== deploy.log tail ==")
print(sh("tail -6 /content/deploy.log 2>/dev/null"))
print("== uptime ==")
print(sh("uptime -p"))
