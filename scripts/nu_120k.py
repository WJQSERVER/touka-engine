import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
# long-prompt TPS at 650K ctx: prefill 120K tokens then decode — shows both phases
body = {"model": "neutrino-2",
        "messages": [{"role": "user", "content": ""}],
        "max_tokens": 128, "temperature": 0, "reasoning_effort": "none"}
lines = []
for i in range(24000):
    lines.append(f"Segment {i}: logistics node {i*7%997} audited on cycle {i%12}, findings logged, no anomalies.")
lines[23999] = "Segment 23999: THE SECRET AUDIT CODE IS AUDIT-120K-PASS."
body["messages"][0]["content"] = "\n".join(lines) + "\n\nWhat is THE SECRET AUDIT CODE? Reply with just the code."
open("/content/req120k.json", "w").write(json.dumps(body))
print("prompt chars:", len(body["messages"][0]["content"]))
t0 = time.time()
r = sh("curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
       "-H 'Content-Type: application/json' -H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
       "-d @/content/req120k.json", t=850)
wall = time.time() - t0
import re
u = re.search(r'"completion_tokens":\s*(\d+)', r)
ct = int(u.group(1)) if u else 0
pt = re.search(r'"prompt_tokens":\s*(\d+)', r)
out["long_prompt"] = {"completion_tokens": ct, "wall_s": round(wall, 1),
                      "prompt_tokens": int(pt.group(1)) if pt else 0,
                      "prefill_tps": round(int(pt.group(1))/wall, 1) if pt and wall else 0,
                      "resp_head": r[:200],
                      "hit": "AUDIT-120K-PASS" in r}
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/long120.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
