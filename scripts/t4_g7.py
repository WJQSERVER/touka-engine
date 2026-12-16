import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("converted listing:")
print(sh("ls /content/touka-engine/converted/ | head -30"))
print("experts_layer files:", sh("ls /content/touka-engine/converted/experts_layer_*.bin 2>/dev/null | wc -l"))
# foreground short run to catch the crash
print("foreground convert (120 s):")
print(sh("cd /content/touka-engine && timeout 120 build/touka_refmt_decode convert repo converted 2>&1 | tail -8"))
