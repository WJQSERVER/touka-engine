import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("dbg-hidden lines in serve_diag.log:")
print(sh("grep -ac 'dbg-hidden' /content/serve_diag.log"))
print(sh("grep -a 'dbg-hidden' /content/serve_diag.log | head -20"))
print("stderr vs stdout: serve_diag.log total lines:", sh("wc -l < /content/serve_diag.log"))
print("last 5:")
print(sh("tail -5 /content/serve_diag.log"))
