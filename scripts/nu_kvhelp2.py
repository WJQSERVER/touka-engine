import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# reinstall (fresh VM) + kv help
out["pip"] = sh("pip install -U fermion-research 2>&1 | tail -1", t=600)
out["serve_help"] = sh("fermion serve --help 2>&1 | grep -A4 -iE '\\-\\-kv|cache' | head -14")
out["all_kv"] = sh("fermion serve --help 2>&1 | grep -oE 'compact|balanced|auto|fp16|bf16|q8|int8|q4' | sort -u | tr '\\n' ' '")
with open("/content/kv_help.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
