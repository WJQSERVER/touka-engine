import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
KEY = "KEY"  # matches the running serve (--api-key KEY from the fallback launch)
out["proc"] = sh("pgrep -a -f 'fermion serve' | head -1")
t0 = time.time()
r = sh("curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
       "-H 'Content-Type: application/json' -H 'Authorization: Bearer KEY' "
       "-d @/content/needle_req.json", t=850)
out["wall"] = round(time.time() - t0, 1)
out["resp"] = r[:400]
import re
u = re.search(r'"completion_tokens":\s*(\d+)', r)
out["completion_tokens"] = int(u.group(1)) if u else 0
pt = re.search(r'"prompt_tokens":\s*(\d+)', r)
out["prompt_tokens"] = int(pt.group(1)) if pt else 0
out["hit"] = "FERMION-256K-OK" in r
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/needle_out2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
