import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# capture ALL dbg-mid lines (layer 0 only, from the first token)
print(sh("grep -a 'dbg-mid' /content/serve_v7.log | head -12"))
print("---dbg-hidden first 6---")
print(sh("grep -a 'dbg-hidden' /content/serve_v7.log | head -6"))
