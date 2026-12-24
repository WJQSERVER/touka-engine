import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# install cloudflared (static binary)
out["install"] = sh("curl -sL -o /usr/local/bin/cloudflared "
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && "
                    "chmod +x /usr/local/bin/cloudflared && cloudflared --version | head -1", t=300)
# quick tunnel (no account) → public URL for the local API
r = sh("cd /content && setsid nohup cloudflared tunnel --url http://127.0.0.1:8000 "
       "> /content/cloudflared.log 2>&1 < /dev/null & sleep 12")
out["tunnel_url"] = sh("grep -oE 'https://[a-z0-9-]+\\.trycloudflare\\.com' /content/cloudflared.log | head -1")
KEY = "SlVHivTXCpIehFIC_8fpmixHPdwtNGoO"
turl = out["tunnel_url"]
if turl:
    out["public_models"] = sh(f"curl -s -m 30 -H 'Authorization: Bearer {KEY}' {turl}/v1/models | head -c 200")
    out["public_chat"] = sh(f"curl -s -m 120 {turl}/v1/chat/completions -H 'Content-Type: application/json' "
                            f"-H 'Authorization: Bearer {KEY}' "
                            f"-d '{{\"model\":\"neutrino-2\",\"messages\":[{{\"role\":\"user\",\"content\":\"What is 17*23? Answer with just the number.\"}}],"
                            f"\"max_tokens\":200,\"reasoning_effort\":\"low\"}}' | head -c 400")
with open("/content/nu_tunnel.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:1500])
