import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
pids = sh("pgrep -f 'fermion serve'")
if pids:
    sh(f"kill {pids}; sleep 3")
# tuning attempt: explicit spec strength + threads
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "--api-key SlVHivTXCpIehFIC_8fpmixHPdwtNGoO --kv compact --ctx 256k "
       "--threads 2 --spec 4 "
       "> /content/serve_tuned.log 2>&1 < /dev/null & sleep 40")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["listening"] = listening
if listening == "1":
    out["ready"] = sh("tail -3 /content/serve_tuned.log 2>/dev/null")
    # TPS run 1: spec=4 threads=2
    t0 = time.time()
    r1 = sh("curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
            "-H 'Content-Type: application/json' "
            "-H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
            "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
            "\"content\":\"Write a detailed 400-word essay about the history of computing.\"}],"
            "\"max_tokens\":512,\"reasoning_effort\":\"none\",\"temperature\":0}'", t=650)
    w1 = time.time() - t0
    import re
    u = re.search(r'"completion_tokens":\s*(\d+)', r1)
    c1 = int(u.group(1)) if u else 0
    out["run_spec4"] = {"completion_tokens": c1, "wall_s": round(w1,1), "tps": round(c1/w1,1) if w1 else 0}
    # TPS run 2: no spec for comparison
    t0 = time.time()
    r2 = sh("curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
            "-H 'Content-Type: application/json' "
            "-H 'Authorization: Bearer SlVHivTXCpIehFIC_8fpmixHPdwtNGoO' "
            "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
            "\"content\":\"Write a detailed 400-word essay about the history of aviation.\"}],"
            "\"max_tokens\":512,\"reasoning_effort\":\"none\",\"temperature\":0}'", t=650)
    w2 = time.time() - t0
    u2 = re.search(r'"completion_tokens":\s*(\d+)', r2)
    c2 = int(u2.group(1)) if u2 else 0
    out["run_spec4_b"] = {"completion_tokens": c2, "wall_s": round(w2,1), "tps": round(c2/w2,1) if w2 else 0}

with open("/content/tuned.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1500])
