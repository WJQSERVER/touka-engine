import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("rms lines:", sh("grep -ac 'dbg-hidden' /content/serve_diag.log"))
print(sh("grep -a 'dbg-hidden' /content/serve_diag.log | head -26"))
