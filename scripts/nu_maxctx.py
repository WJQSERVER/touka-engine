import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
# max ctx test at --kv compact (4-bit): doctor said 4-bit fits 900,096 tokens of
# context on this GPU. Try 512K first (well within), then push higher.
KEY = "KEY"
pids = sh("pgrep -f 'fermion serve'")
if pids:
    sh(f"kill {pids}; sleep 2")

r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "--api-key KEY --kv compact --ctx 512k "
       "> /content/serve_512k.log 2>&1 < /dev/null & sleep 40")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["512k_listening"] = listening
out["512k_log"] = sh("tail -4 /content/serve_512k.log 2>/dev/null")
out["gpu_512k"] = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")

# quick generation at 512k ctx to confirm it actually serves
out["gen_512k"] = sh("curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions "
                     "-H 'Content-Type: application/json' -H 'Authorization: Bearer KEY' "
                     "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
                     "\"content\":\"hi\"}],\"max_tokens\":8,\"temperature\":0}' | head -c 200")

# now push to 768k
if listening == "1":
    pids = sh("pgrep -f 'fermion serve'")
    sh(f"kill {pids}; sleep 3")
r = sh("cd /content && setsid nohup fermion serve neutrino-2 --host 0.0.0.0 --port 8000 "
       "--api-key KEY --kv compact --ctx 768k "
       "> /content/serve_768k.log 2>&1 < /dev/null & sleep 40")
listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
out["768k_listening"] = listening
out["768k_log"] = sh("tail -4 /content/serve_768k.log 2>/dev/null")
out["gpu_768k"] = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
if listening == "1":
    out["gen_768k"] = sh("curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions "
                         "-H 'Content-Type: application/json' -H 'Authorization: Bearer KEY' "
                         "-d '{\"model\":\"neutrino-2\",\"messages\":[{\"role\":\"user\","
                         "\"content\":\"hi\"}],\"max_tokens\":8,\"temperature\":0}' | head -c 200")

with open("/content/maxctx.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
