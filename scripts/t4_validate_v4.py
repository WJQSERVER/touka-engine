import json
import subprocess
import time

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}

# 1) wait for the deploy to fully finish (61+ files incl. experts payloads)
deadline = time.time() + 1200
converted = 0
while time.time() < deadline:
    converted = int(sh("ls /content/touka-engine/converted/ 2>/dev/null | wc -l") or 0)
    if converted >= 61:
        break
    time.sleep(30)
out["converted"] = converted

# 2) regenerate signs (o-only) if missing
out["signs"] = sh("ls -la /content/touka-engine/converted/layer_hadamard_signs.bin 2>/dev/null | awk '{print $5}'")
if not out["signs"]:
    out["signs"] = sh("cd /content/touka-engine && python3 scripts/gen_hadamard_signs.py 2>&1 | tail -1")

# 3) pull the latest runtime (9-probe instrumentation + hooks) and rebuild
out["git"] = sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
                "git reset --hard FETCH_HEAD >/dev/null && git log --oneline -1")
out["rebuild"] = sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
                    "cmake --build build --parallel 2>&1 | tail -1")

# 4) fresh serve
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_v4.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|block-Hadamard|E]' /content/serve_v4.log | tail -3")

# 5) three prompts + diagnostics
out["infer1"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:300]
time.sleep(1)
out["infer2"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"Once upon a time\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:300]
out["infer3"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"Water boils at\","
                   "\"max_tokens\":12,\"temperature\":0}'")[:250]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
out["metrics"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/metrics")[:200]
# per-layer curves from the latest run
out["mid"] = sh("grep -a 'dbg-mid' /content/serve_v4.log | head -40")
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_v4.log | tail -26")

with open("/content/validate_v4.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:4000])
