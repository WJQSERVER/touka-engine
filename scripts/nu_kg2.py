import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
import re
# runC completion (the script above hit the "already running" guard — the OLD
# serve from 21:07 was still bound; kill it and rerun runC)
pids = sh("pgrep -f 'fermion serve'")
if pids:
    sh(f"kill {pids}; sleep 3")
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "--api-key SlVHivTXCpIehFIC_8fpmixHPdwtNGoO --kv compact --ctx 256k "
       "> /content/serve_kg2.log 2>&1 < /dev/null & sleep 40")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["listening"] = listening
if listening == "1":
    for tag, topic in [("runC", "medicine")]:
        t0 = time.time()
        r = sh("curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
               "-H 'Content-Type: application/json' "
               "-H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
               "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
               "\"content\":\"Write a detailed 400-word essay about the history of " + topic + ".\"}],"
               "\"max_tokens\":512,\"reasoning_effort\":\"none\",\"temperature\":0}'", t=650)
        w = time.time() - t0
        u = re.search(r'"completion_tokens":\s*(\d+)', r)
        c = int(u.group(1)) if u else 0
        out[tag] = {"completion_tokens": c, "wall_s": round(w,1), "tps": round(c/w,1) if w else 0}
    out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/kg2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1000])
