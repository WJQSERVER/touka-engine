import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# poll the 900k serve until listening or error (weights cached now)
deadline = time.time() + 1100
listening = "0"
while time.time() < deadline:
    listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
    if listening == "1":
        break
    log = sh("tail -2 /content/serve_900k.log 2>/dev/null")
    if "rror" in log or "OOM" in log or "Traceback" in log:
        out["error"] = log
        break
    time.sleep(20)
out["listening"] = listening
out["log_tail"] = sh("tail -5 /content/serve_900k.log 2>/dev/null")
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
if listening == "1":
    KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
    out["gen"] = sh("curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions "
                    "-H 'Content-Type: application/json' -H 'Authorization: Bearer KEY' "
                    "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
                    "\"content\":\"hi\"}],\"max_tokens\":8,\"temperature\":0}' | head -c 200")
    # TPS probe at 900k ctx setting (decode-only, empty context)
    t0 = time.time()
    r = sh("curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions "
           "-H 'Content-Type: application/json' -H 'Authorization: Bearer KEY' "
           "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
           "\"content\":\"Count from 1 to 100 slowly.\"}],\"max_tokens\":256,"
           "\"temperature\":0,\"reasoning_effort\":\"none\"}'", t=350)
    wall = time.time() - t0
    import re
    u = re.search(r'"completion_tokens":\s*(\d+)', r)
    ct = int(u.group(1)) if u else 0
    out["tps_ctx900k"] = {"completion_tokens": ct, "wall_s": round(wall,1),
                          "tps": round(ct/wall,1) if wall else 0}
    out["gpu_after"] = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")

with open("/content/maxctx900.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
