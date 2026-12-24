import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
out["gpu"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
# 1) install the fermion runtime
out["pip"] = sh("pip install -U fermion-research 2>&1 | tail -3", t=900)
out["fermion_ver"] = sh("fermion --version 2>&1 | head -2 || fermion --help 2>&1 | head -6")
print(json.dumps(out, indent=1)[:2000])
