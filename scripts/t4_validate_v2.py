import json
import subprocess
import time

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
# wait for the convert's experts phase (background in full_deploy)
for i in range(24):
    converted = sh("ls /content/touka-engine/converted/ 2>/dev/null | wc -l")
    running = sh("pgrep -c -f touka_refmt_decode")
    if converted.strip().isdigit() and int(converted) >= 61:
        break
    if running == "0":
        # convert died — restart it (resume skips existing)
        sh("cd /content/touka-engine && setsid nohup build/touka_refmt_decode convert repo converted "
           "> /content/convert_v2.log 2>&1 < /dev/null & sleep 5")
    time.sleep(30)
out["converted"] = sh("ls /content/touka-engine/converted/ | wc -l")

# fresh serve once complete
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_v2.log 2>&1 < /dev/null & sleep 140")
out["init"] = sh("grep -E 'forward_init|block-Hadamard|E]' /content/serve_v2.log | tail -3")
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

with open("/content/validate_v2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2400])
