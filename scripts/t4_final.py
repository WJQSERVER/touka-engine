import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
out["rebuild"] = sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
                    "git reset --hard FETCH_HEAD >/dev/null && export PATH=/tmp/llvm23/bin:$PATH && "
                    "cmake --build build --parallel 2>&1 | tail -1")
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_final.log 2>&1 < /dev/null & sleep 140")
out["infer1"] = sh("curl -s -m 60 http://127.0.0.1:18080/v1/completions -H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                   "\"max_tokens\":12,\"temperature\":0}'")[:250]
out["infer2"] = sh("curl -s -m 60 http://127.0.0.1:18080/v1/completions -H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"Once upon a time\","
                   "\"max_tokens\":12,\"temperature\":0}'")[:250]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
with open("/content/final_diag.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1200])
