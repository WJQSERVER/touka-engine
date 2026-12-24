import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# which serve is up? (int8 256k attempt or compact fallback)
out["proc"] = sh("pgrep -a -f 'fermion serve' | head -1")
# needle test at ~106K tokens (fits both)
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
t0 = time.time()
r = sh("curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
       "-H 'Content-Type: application/json' -H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
       "-d @/content/needle_req.json", t=850)
out["wall"] = round(time.time() - t0, 1)
out["resp"] = r[:300]
import re
u = re.search(r'"completion_tokens":\s*(\d+)', r)
out["completion_tokens"] = int(u.group(1)) if u else 0
pt = re.search(r'"prompt_tokens":\s*(\d+)', r)
out["prompt_tokens"] = int(pt.group(1)) if pt else 0
out["hit"] = "FERMION-256K-OK" in r
with open("/content/needle_out.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
