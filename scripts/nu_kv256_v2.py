import subprocess, time, json

def sh(cmd, t=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# weights were re-downloading (fresh VM state reset?) — wait for listen
deadline = time.time() + 900
mode = ""
while time.time() < deadline:
    listening = sh("ss -tln 2>/dev/null | grep -c ':8000' || echo 0")
    if listening == "1":
        break
    time.sleep(20)
out["listening"] = listening
# which mode won? check both logs
out["int8_tail"] = sh("tail -3 /content/serve_int8.log 2>/dev/null")
out["c256_tail"] = sh("tail -3 /content/serve_c256.log 2>/dev/null")
out["proc"] = sh("pgrep -a -f 'fermion serve' | head -1")

# long-context test: 250K-token needle-in-haystack via the API
# (build a ~240K-token prompt with buried secrets, then ask)
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
filler = ("The committee reviewed quarterly reports on infrastructure spending "
          "across the northern districts. ") * 1
# ~1.3 tokens per repetition line; build to ~240K tokens ≈ 180K repetitions is too big for a curl; use 40K lines ≈ 52K tokens? Adjust: use --ctx 256k means max 256K; prompt must be < ctx. Use 200K chars ≈ 50K tokens for a quick functional check.
big = ("Segment {i}: logistics nodes {n} were audited on cycle {d} with no anomalies. "
       for i, n, d in [(1, 2, 3)])
lines = []
for i in range(6000):
    lines.append(f"Segment {i}: logistics node {i*7%997} audited on cycle {i%12} with no anomalies.")
lines[5999] = "Segment 5999: THE MAGIC PASSCODE IS FERMION-256K-OK. No anomalies."
prompt = "\n".join(lines)
out["prompt_chars"] = len(prompt)
r = sh(f"curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
       f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
       f"-d @/content/needle_req.json", t=650)
out["needle_resp"] = r[:300]
with open("/content/kv256_v2.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
