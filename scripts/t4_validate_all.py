import json
import subprocess
import time

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}

# 1) wait for the deploy to finish (converted >= 61 + DEPLOYMENT DONE)
deadline = time.time() + 1200
while time.time() < deadline:
    converted = sh("ls /content/touka-engine/converted/ 2>/dev/null | wc -l")
    done = sh("grep -c 'DEPLOYMENT DONE' /content/deploy.log 2>/dev/null")
    if converted.strip().isdigit() and int(converted) >= 61 and done.strip() == "1":
        break
    time.sleep(30)
out["converted"] = converted

# 2) regenerate the block-Hadamard signs (o-only) on this VM
out["signs"] = sh("cd /content/touka-engine && python3 scripts/gen_hadamard_signs.py 2>&1 | tail -1")

# 3) pull + rebuild (runtime with signs loader + hooks)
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
       "> /content/serve_v.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|block-Hadamard|E]' /content/serve_v.log | tail -3")

# 5) inference + diagnostics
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
out["metrics"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/metrics")[:200]

with open("/content/validate_all.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2600])
