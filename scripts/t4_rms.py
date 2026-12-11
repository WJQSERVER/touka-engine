import subprocess, time, json

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# one inference + capture the per-layer RMS lines
out = {}
out["infer"] = sh("curl -s -m 60 http://127.0.0.1:18080/v1/completions "
                  "-H 'Content-Type: application/json' "
                  "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                  "\"max_tokens\":4,\"temperature\":0}'")[:200]
time.sleep(1)
out["rms"] = sh("grep -a 'dbg-hidden' /content/serve_diag.log | tail -50")
with open("/content/rms_log.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2400])
