import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# restart with an API key (0.0.0.0 requires it) — expose via cloudflared later
out["gen_key"] = sh("python3 -c \"import secrets; print(secrets.token_urlsafe(24))\"")
api_key = out["gen_key"]
r = sh(f"cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 --api-key {api_key} "
       f"> /content/fermion_serve.log 2>&1 < /dev/null & sleep 5")
print(json.dumps({"api_key": api_key, "note": "serve restarted with auth; weights downloading"}, indent=1))
