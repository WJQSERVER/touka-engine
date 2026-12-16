import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
out["converted"] = sh("ls /content/touka-engine/converted/ | wc -l")
out["signs"] = sh("ls -la /content/touka-engine/converted/layer_hadamard_signs.bin | awk '{print $5}'")
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_g8.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|E]' /content/serve_g8.log | tail -2")
out["gauge"] = sh("grep -E 'block-Hadamard|gauge' /content/serve_g8.log | tail -1")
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
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_g8.log | tail -26")
with open("/content/g8.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:3000])
