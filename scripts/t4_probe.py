import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so TOUKA_DEBUG_HIDDEN=1 && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_probe.log 2>&1 < /dev/null & sleep 140")
out = {}
out["init"] = sh("grep -E 'forward_init|block-Hadamard' /content/serve_probe.log | tail -2")
out["infer1"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                   "-H 'Content-Type: application/json' "
                   "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                   "\"max_tokens\":8,\"temperature\":0}'")[:200]
time.sleep(1)
out["mid"] = sh("grep -a 'dbg-mid' /content/serve_probe.log | head -20")
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_probe.log | tail -8")
with open("/content/probe.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:3000])
