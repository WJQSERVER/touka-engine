#!/usr/bin/env python3
"""One-shot T4 diagnostic: restart serve with the latest binary, run inference,
and capture /v1/debug + /v1/metrics + logits to /content/diag_out.json.

Designed for a single colab exec call (all output lands in one file) —
survives the exec-channel fragmentation that has plagued interactive runs.
Usage: colab exec -s touka-t4 -f scripts/t4_diag.py
"""
import json
import subprocess
import time

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

out = {}
out["git"] = sh("cd /content/touka-engine && git log --oneline -1")
out["uptime"] = sh("uptime -p")
out["gpu"] = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null")

# kill any stale serve by pid list
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_diag.log 2>&1 < /dev/null & sleep 150")
out["init"] = sh("grep -E 'forward_init|E]' /content/serve_diag.log | tail -2")
out["infer"] = sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions "
                  "-H 'Content-Type: application/json' "
                  "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                  "\"max_tokens\":16,\"temperature\":0}'")[:400]
time.sleep(1)
out["debug"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug")
out["metrics"] = sh("curl -s -m 10 http://127.0.0.1:18080/v1/metrics")
out["log"] = sh("tail -8 /content/serve_diag.log")

with open("/content/diag_out.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
