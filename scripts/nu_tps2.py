import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# install + serve (new VM)
out["pip"] = sh("pip install -U fermion-research 2>&1 | tail -1", t=600)
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
r = sh(f"cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 --api-key {KEY} "
       f"> /content/fermion_serve.log 2>&1 < /dev/null & sleep 5")

# wait for the weights download + model build (first run ~8-15 min)
deadline = time.time() + 1100
while time.time() < deadline:
    listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
    if listening == "1":
        break
    time.sleep(30)
out["ready"] = sh("tail -3 /content/fermion_serve.log 2>/dev/null")
out["listening"] = listening

# TPS test: 512-token generation, measure wall time + completion tokens
t0 = time.time()
resp = sh(f"curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
          f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
          f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
          f"\"content\":\"Write a detailed 400-word essay about the history of computing.\"}}],"
          f"\"max_tokens\":512,\"reasoning_effort\":\"none\"}}'", t=850)
wall = time.time() - t0
out["resp"] = resp[:200]
import re
u = re.search(r'"completion_tokens":\s*(\d+)', resp)
ct = int(u.group(1)) if u else 0
pt = re.search(r'"prompt_tokens":\s*(\d+)', resp)
out["wall_s"] = round(wall, 1)
out["completion_tokens"] = ct
out["decode_tps"] = round(ct / wall, 1) if wall > 0 else 0
if pt:
    out["prompt_tokens"] = int(pt.group(1))

# second run: reasoning mode (thinking + answer)
t0 = time.time()
resp2 = sh(f"curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
           f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
           f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
           f"\"content\":\"Prove that sqrt(2) is irrational.\"}}],"
           f"\"max_tokens\":512,\"reasoning_effort\":\"low\"}}'", t=850)
wall2 = time.time() - t0
u2 = re.search(r'"completion_tokens":\s*(\d+)', resp2)
ct2 = int(u2.group(1)) if u2 else 0
out["reason_wall_s"] = round(wall2, 1)
out["reason_completion_tokens"] = ct2
out["reason_tps"] = round(ct2 / wall2, 1) if wall2 > 0 else 0
out["reason_snippet"] = resp2[:200]

# GPU util under load
out["gpu"] = sh("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader")

with open("/content/tps.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
