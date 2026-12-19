import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
         "timeout 150 build/touka_refmt_decode convert repo converted 2>&1 | tail -12"))
print("---- converted after ----")
print(sh("ls /content/touka-engine/converted/ | wc -l"))
print(sh("ls /content/touka-engine/converted/experts_layer_*.bin 2>/dev/null | wc -l"))
