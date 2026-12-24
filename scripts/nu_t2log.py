import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("t2 log:")
print(sh("tail -8 /content/serve_t2.log 2>/dev/null"))
print("tuned log:")
print(sh("tail -8 /content/serve_tuned.log 2>/dev/null"))
