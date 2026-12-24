import subprocess, time, json

def sh(cmd, t=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace", timeout=t)
    return (p.stdout + p.stderr).strip()

out = {}
# 1) fermion's model cache dir — draft head files
out["cache_dir"] = sh("ls -la /root/.fermion/models/ 2>/dev/null | head -12")
# 2) doctor: draft_head line
out["doctor"] = sh("fermion doctor 2>&1 | grep -iE 'draft|spec' | head -3")
# 3) serve log: spec/draft mentions
out["serve_log"] = sh("grep -iaE 'draft|spec' /content/fermion_serve.log | head -6")
# 4) draft head weights file size (Neutrino-2-Draft is ~131 MB)
out["draft_files"] = sh("find /root/.fermion -iname '*draft*' -exec ls -la {} \\; 2>/dev/null | head -6")
with open("/content/draft_check.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2000])
