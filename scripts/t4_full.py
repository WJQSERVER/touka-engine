import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
out["git"] = sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
                "git reset --hard FETCH_HEAD >/dev/null && git log --oneline -1")
out["rebuild"] = sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
                    "cmake --build build --parallel 2>&1 | tail -1")
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted TOUKA_DEBUG_HIDDEN=1 "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_diag.log 2>&1 < /dev/null & sleep 150")
out["init"] = sh("grep -E 'forward_init|E]' /content/serve_diag.log | tail -2")
out["infer"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                  "-H 'Content-Type: application/json' "
                  "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                  "\"max_tokens\":16,\"temperature\":0}'")[:300]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
out["metrics"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/metrics")[:200]
out["log"] = sh("tail -4 /content/serve_diag.log")
out["dbg_hidden"] = sh("grep -a 'dbg-hidden' /content/serve_diag.log | head -52")
out["dbg_flag_env"] = sh("cat /proc/$(pgrep -f 'build/src/touka' | head -1)/environ 2>/dev/null | tr '\\0' '\\n' | grep DEBUG")
out["dbg_count"] = sh("grep -ac 'dbg-hidden' /content/serve_diag.log")
out["strings"] = sh("strings /content/touka-engine/build/src/touka | grep -c 'dbg-hidden'")
with open("/content/diag_out.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1500])
