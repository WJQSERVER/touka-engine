import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("serve_g9.log full (first 30):")
print(sh("head -30 /content/serve_g9.log 2>/dev/null"))
