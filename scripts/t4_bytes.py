import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

print(sh("cd /content/touka-engine && python3 -c \"\n"
         "data = open('converted/split.json','rb').read()\n"
         "i = data.find(b'layer_01')\n"
         "print('layer_01 at byte', i)\n"
         "print(repr(data[i-80:i+240]))\n"
         "\" 2>&1 | tail -4"))
