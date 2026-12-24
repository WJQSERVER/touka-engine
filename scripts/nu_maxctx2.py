import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# reinstall + serve at max ctx (compact 4-bit): jump straight to 900k (doctor's max)
out["pip"] = sh("pip install -U fermion-research 2>&1 | tail -1", t=600)
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       f"--api-key {KEY} --kv compact --ctx 900k "
       "> /content/serve_900k.log 2>&1 < /dev/null & sleep 5")
out["log"] = sh("tail -3 /content/serve_900k.log 2>/dev/null")
print(json.dumps(out, indent=1)[:800])
