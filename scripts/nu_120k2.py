import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# the 120K prefill timed out at 800 s (still computing) — retry with a longer
# window and stream=true so we can see progress
out["check_gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
out["proc"] = sh("pgrep -a -f 'fermion serve' | head -1")
# retry with curl -m 1500 (prefill of 120K on T4 takes a while: ~500 tok/s → 240 s + decode)
t0 = time.time()
r = sh("curl -s -m 1500 http://127.0.0.1:8000/v1/chat/completions "
       "-H 'Content-Type: application/json' -H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
       "-d @/content/req120k.json", t=1550)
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
out["gpu_after"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/long120_v2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
