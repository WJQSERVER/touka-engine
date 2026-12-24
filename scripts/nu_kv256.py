import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
pids = sh("pgrep -f 'fermion serve'")
if pids:
    sh(f"kill {pids}; sleep 3")

# Attempt 1: Q8 (int8) KV storage at 256K
out["try_int8"] = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
                     "--api-key KEY --kv fp16 --kv-dtype int8 --ctx 256k "
                     "> /content/serve_int8.log 2>&1 < /dev/null & sleep 45")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["int8_listening"] = listening
out["int8_log"] = sh("tail -5 /content/serve_int8.log 2>/dev/null")
if listening != "1":
    # failed (OOM or unsupported) — fallback: compact 4-bit at 256K
    pids = sh("pgrep -f 'fermion serve'")
    if pids:
        sh(f"kill {pids}; sleep 2")
    out["fallback"] = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
                         "--api-key KEY --kv compact --ctx 256k "
                         "> /content/serve_c256.log 2>&1 < /dev/null & sleep 45")
    listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
    out["c256_listening"] = listening
    out["c256_log"] = sh("tail -5 /content/serve_c256.log 2>/dev/null")

with open("/content/kv256.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
