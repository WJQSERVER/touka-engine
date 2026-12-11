import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("count:", sh("grep -ac 'dbg-hidden' /content/serve_rms.log"))
print(sh("grep -a 'dbg-hidden' /content/serve_rms.log | head -26"))
