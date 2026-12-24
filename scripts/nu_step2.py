import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
out["doctor"] = sh("fermion doctor 2>&1 | tail -12", t=300)

# serve in background (first run downloads the 4.80 GB server weights)
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "> /content/fermion_serve.log 2>&1 < /dev/null & sleep 5")
print(json.dumps(out, indent=1)[:1500])
