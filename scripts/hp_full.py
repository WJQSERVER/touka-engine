import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# capture the FULL cb output to a file (exec truncates long output)
print(sh("python3 /tmp/hp_cb.py > /tmp/hp_out.txt 2>&1; grep -cE 'MISMATCH|FAIL|overflow' /tmp/hp_out.txt; echo '---'; grep -E 'MISMATCH|FAIL|overflow|foreach' /tmp/hp_out.txt | head -6"))
print("---- non-OK lines ----")
print(sh("grep -av ': OK' /tmp/hp_out.txt | head -10"))
