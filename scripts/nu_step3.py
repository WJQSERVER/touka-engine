import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# poll the serve log until the API is up (first run: 4.8 GB weights download)
deadline = time.time() + 900
while time.time() < deadline:
    log = sh("tail -4 /content/fermion_serve.log 2>/dev/null")
    listening = sh("ss -tln 2>/dev/null | grep -c ':8000' 2>/dev/null || echo 0")
    if listening == "1":
        break
    time.sleep(20)
out["log_tail"] = sh("tail -8 /content/fermion_serve.log 2>/dev/null")
out["port"] = sh("ss -tln 2>/dev/null | grep ':8000' | head -1")
out["models"] = sh("curl -s -m 15 http://127.0.0.1:8000/v1/models | head -c 400")

with open("/content/nu_ready.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
