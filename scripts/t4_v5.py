import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# PATIENT: wait for the --skip-experts deploy (fast, ~10 min), then signs +
# rebuild + serve + 3-prompt inference + /v1/debug. All output to one file.
out = {}
deadline = time.time() + 900
while time.time() < deadline:
    done = sh("grep -c 'DEPLOYMENT DONE' /content/deploy.log 2>/dev/null") or "0"
    if done == "1":
        break
    time.sleep(30)
out["deploy_done"] = done
out["converted"] = sh("ls /content/touka-engine/converted/ | wc -l")

# signs (if the deploy's convert skipped them — it runs gen on first boot only)
out["signs"] = sh("ls -la /content/touka-engine/converted/layer_hadamard_signs.bin 2>/dev/null | awk '{print $5}'")
if not out["signs"]:
    out["signs"] = sh("cd /content/touka-engine && python3 scripts/gen_hadamard_signs.py 2>&1 | tail -1")

out["pull"] = sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
                 "git reset --hard FETCH_HEAD >/dev/null && git log --oneline -1")
out["rebuild"] = sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
                    "cmake --build build --parallel 2>&1 | tail -1")

pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_v5.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|block-Hadamard|E]' /content/serve_v5.log | tail -3")

out["infer1"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:280]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
out["infer2"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"Once upon a time\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:280]
out["mid"] = sh("grep -a 'dbg-mid' /content/serve_v5.log | head -20")
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_v5.log | tail -26")

with open("/content/v5.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:3500])
