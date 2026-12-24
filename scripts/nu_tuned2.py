import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# the tuned serve didn't bind — check why, then retry with correct syntax
out["tuned_log"] = sh("tail -6 /content/serve_tuned.log 2>/dev/null")
# likely: --spec expects a specific value; try without --spec first (draft auto),
# and --threads 2
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "--api-key SlVHivTXCpIehFIC_8fpmixHPdwtNGoO --kv compact --ctx 256k --threads 2 "
       "> /content/serve_t2.log 2>&1 < /dev/null & sleep 40")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["listening"] = listening
if listening == "1":
    out["ready"] = sh("tail -3 /content/serve_t2.log 2>/dev/null")
    for tag, prompt in [("runA", "Write a detailed 400-word essay about the history of computing."),
                        ("runB", "Write a detailed 400-word essay about the history of aviation."),
                        ("runC", "Write a detailed 400-word essay about the history of medicine.")]:
        t0 = time.time()
        r = sh("curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
               "-H 'Content-Type: application/json' "
               "-H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
               "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
               "\"content\":\"" + prompt + "\"}],"
               "\"max_tokens\":512,\"reasoning_effort\":\"none\",\"temperature\":0}'", t=650)
        w = time.time() - t0
        import re
        u = re.search(r'"completion_tokens":\s*(\d+)', r)
        c = int(u.group(1)) if u else 0
        out[tag] = {"completion_tokens": c, "wall_s": round(w,1),
                    "tps": round(c/w,1) if w else 0}
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
with open("/content/tuned2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
