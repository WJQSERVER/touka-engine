import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
out["serve_help"] = sh("fermion serve --help 2>&1 | head -40")
out["chat_help"] = sh("fermion chat --help 2>&1 | grep -iE 'kv|ctx' | head -6")
with open("/content/kv_help.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2500])
