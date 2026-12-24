import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
out["models"] = sh(f"curl -s -m 15 -H 'Authorization: Bearer {KEY}' http://127.0.0.1:8000/v1/models | head -c 400")
out["chat"] = sh(f"curl -s -m 120 http://127.0.0.1:8000/v1/chat/completions "
                 f"-H 'Content-Type: application/json' -H 'Authorization: Bearer {KEY}' "
                 f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\","
                 f"\"content\":\"Prove there are infinitely many primes of the form 4k+3.\"}}],"
                 f"\"max_tokens\":300,\"reasoning_effort\":\"low\"}}' | head -c 900")
with open("/content/nu_api_test.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
