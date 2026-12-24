import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
KEY = "KEY"  # matches the running serve (--api-key KEY)
# decode TPS at 650K ctx setting (empty context — pure decode speed)
t0 = time.time()
r = sh("curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions "
       "-H 'Content-Type: application/json' -H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
       "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
       "\"content\":\"Count from 1 to 100 slowly, one number per line.\"}],"
       "\"max_tokens\":256,\"temperature\":0,\"reasoning_effort\":\"none\"}'", t=350)
wall = time.time() - t0
import re
u = re.search(r'"completion_tokens":\s*(\d+)', r)
ct = int(u.group(1)) if u else 0
pt = re.search(r'"prompt_tokens":\s*(\d+)', r)
out["tps_650k_ctx"] = {"completion_tokens": ct, "wall_s": round(wall, 1),
                       "tps": round(ct / wall, 1) if wall else 0,
                       "prompt_tokens": int(pt.group(1)) if pt else 0,
                       "resp_head": r[:150]}
# GPU state
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/tps650.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
