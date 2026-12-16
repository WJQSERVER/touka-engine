import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print("convert_resume.log tail:")
print(sh("tail -6 /content/convert_resume.log 2>/dev/null"))
print("convert proc:", sh("pgrep -a -f touka_refmt_decode | head -1 || echo none"))
print("CPU:", sh("ps -o pcpu,etime -p $(pgrep -f touka_refmt_decode | head -1) 2>/dev/null | tail -1"))
print("converted:", sh("ls /content/touka-engine/converted/ | wc -l"))
