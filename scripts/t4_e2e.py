import json
import subprocess, time

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# single-shot: wait for deploy, then gen signs + pull + rebuild + serve + diag
time.sleep(600)
out = {}
out["deploy"] = sh("tail -3 /content/deploy.log 2>/dev/null")
out["converted"] = sh("ls /content/touka-engine/converted/ 2>/dev/null | wc -l")

# 1) generate the block-Hadamard signs (torch on the VM)
out["signs"] = sh("cd /content/touka-engine && pip install -q scipy 2>&1 | tail -1; "
                  "python3 scripts/gen_hadamard_signs.py 2>&1 | tail -2")

# 2) pull the latest runtime (signs loader + hooks) and rebuild
out["git"] = sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
                "git reset --hard FETCH_HEAD >/dev/null && git log --oneline -1")
out["rebuild"] = sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
                    "cmake --build build --parallel 2>&1 | tail -1")

# 3) fresh serve
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_final2.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|E]' /content/serve_final2.log | tail -2")
out["gauge"] = sh("grep -E 'block-Hadamard|gauge' /content/serve_final2.log | tail -2")

# 4) inference + diagnostics
out["infer1"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:300]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
out["infer2"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"Once upon a time\","
                   "\"max_tokens\":16,\"temperature\":0}'")[:300]
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_final2.log | tail -26")

with open("/content/final2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:3000])
