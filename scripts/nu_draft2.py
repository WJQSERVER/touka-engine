import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# reinstall + serve (fresh VM), wait for ready, THEN check draft state
out["pip"] = sh("pip install -U fermion-research 2>&1 | tail -1", t=600)
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
r = sh(f"cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 --api-key {KEY} "
       f"> /content/fermion_serve.log 2>&1 < /dev/null & sleep 5")

# wait for weights download + ready (log line)
deadline = time.time() + 1100
while time.time() < deadline:
    ready = sh("grep -c 'Neutrino-2 ready' /content/fermion_serve.log 2>/dev/null")
    if ready == "1":
        break
    time.sleep(30)
out["ready_line"] = sh("grep -a 'ready\\|Draft\\|draft\\|spec' /content/fermion_serve.log | head -5")

# draft head state
out["doctor_draft"] = sh("fermion doctor 2>&1 | grep -iE 'draft|spec' | head -3")
out["draft_files"] = sh("find /root/.fermion -iname '*draft*' 2>/dev/null | head -4")
out["cache_listing"] = sh("ls -la /root/.fermion/models/ 2>/dev/null | head -8")
out["log_spec"] = sh("grep -iaE 'draft|spec' /content/fermion_serve.log | head -5")

# TPS with draft (speculative) vs official numbers — 256-token run
t0 = time.time()
resp = sh(f"curl -s -m 800 http://127.0.0.1:8000/v1/chat/completions "
          f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
          f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
          f"\"content\":\"Explain how TLS 1.3 differs from TLS 1.2, in detail.\"}}],"
          f"\"max_tokens\":384,\"reasoning_effort\":\"none\"}}'", t=850)
wall = time.time() - t0
import re
u = re.search(r'"completion_tokens":\s*(\d+)', resp)
ct = int(u.group(1)) if u else 0
out["wall_s"] = round(wall, 1)
out["completion_tokens"] = ct
out["tps"] = round(ct / wall, 1) if wall > 0 else 0

with open("/content/draft_check.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
