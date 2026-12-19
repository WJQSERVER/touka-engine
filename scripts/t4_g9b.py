import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print(sh("ls -la /content/serve_g9.log 2>/dev/null"))
print(sh("wc -c /content/serve_g9.log 2>/dev/null"))
print(sh("od -c /content/serve_g9.log 2>/dev/null | head -6"))
