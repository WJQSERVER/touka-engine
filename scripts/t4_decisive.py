import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# THE decisive query: latest pull + rebuild + serve + inference + FULL mid capture
print(sh("cd /content/touka-engine && git fetch --depth 1 origin main && "
         "git reset --hard FETCH_HEAD >/dev/null && git log --oneline -1"))
print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
         "touch src/runtime/forward.c && cmake --build build --parallel 2>&1 | tail -1"))
pids = sh("pgrep -f 'build/src/touka'")
if pids:
    sh(f"kill {pids}; sleep 2")
r = sh("cd /content/touka-engine && export TOUKA_MODEL_DIR=/content/touka-engine/converted "
       "TOUKA_PLUGIN=/content/touka-engine/build/libtouka_cuda.so TOUKA_DEBUG_HIDDEN=1 && "
       "setsid nohup build/src/touka serve --port 18080 --model inkling2-mini "
       "> /content/serve_v7.log 2>&1 < /dev/null & sleep 140")
print("init:", sh("grep -E 'forward_init|block-Hadamard' /content/serve_v7.log | tail -2"))
print("INF:", sh("curl -s -m 90 http://127.0.0.1:18080/v1/completions -H 'Content-Type: application/json' "
                 "-d '{\"model\":\"inkling2-mini\",\"prompt\":\"The capital of France is\","
                 "\"max_tokens\":8,\"temperature\":0}'")[:200])
time.sleep(1)
print("MID count:", sh("grep -ac 'dbg-mid' /content/serve_v7.log"))
print("MID layer 0-1:", sh("grep -a 'dbg-mid' /content/serve_v7.log | head -2"))
print("DBG:", sh("curl -s -m 10 http://127.0.0.1:18080/v1/debug"))
