import json, subprocess

# build the needle request body server-side (too big for a curl -d inline)
prompt_lines = []
for i in range(6000):
    prompt_lines.append(f"Segment {i}: logistics node {i*7%997} audited on cycle {i%12} with no anomalies.")
prompt_lines[5999] = "Segment 5999: THE MAGIC PASSCODE IS FERMION-256K-OK. No anomalies."
prompt = "\n".join(prompt_lines)
body = {"model": "neutrino-2",
        "messages": [{"role": "user", "content": prompt + "\n\nWhat is THE MAGIC PASSCODE? Reply with just the code."}],
        "max_tokens": 32, "temperature": 0}
open("/content/needle_req.json", "w").write(json.dumps(body))
print("prompt chars:", len(prompt), "≈ tokens:", len(prompt)//4)
