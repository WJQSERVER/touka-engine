import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
out = {}

# 1) long-generation TPS test (math reasoning, 512 tokens, effort low)
out["math_512"] = sh(f"curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
                     f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
                     f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
                     f"\"content\":\"Prove that the square root of 2 is irrational, with full detail.\"}}],"
                     f"\"max_tokens\":512,\"reasoning_effort\":\"low\"}}'", t=650)
time.sleep(2)

# 2) chat-style TPS (512 tokens)
out["chat_512"] = sh(f"curl -s -m 600 http://127.0.0.1:8000/v1/chat/completions "
                     f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
                     f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
                     f"\"content\":\"Write a 300-word story about a robot learning to paint.\"}}],"
                     f"\"max_tokens\":512,\"reasoning_effort\":\"low\"}}'", t=650)
time.sleep(2)

# 3) usage stats for token throughput (both runs report prompt/completion tokens + timing)
out["metrics"] = sh("curl -s -m 10 http://127.0.0.1:8000/v1/metrics 2>/dev/null | head -c 400")

# 4) nvidia-smi during load is gone; capture GPU util now
out["gpu"] = sh("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader")

with open("/content/tps_test.json", "w") as f:
    json.dump(out, f, indent=1)

# extract usage blocks for TPS computation
import re
for name in ("math_512", "chat_512"):
    u = re.search(r'"usage":\s*(\{[^}]+\})', out.get(name, ""))
    if u:
        print(f"--- {name} usage ---")
        print(u.group(1))
print("---metrics---")
print(out["metrics"][:400])
print("---gpu---")
print(out["gpu"])
