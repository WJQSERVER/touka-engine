#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase B: poll the detached deployment via `colab exec` (short commands,
immune to WebSocket drops). Run this from the HOST on a kept session:

    colab exec -s touka-t4 < this_file

Actually the exec interface takes a script path; simplest is to run:
    colab exec -s touka-t4 --file colab/deploy_poll.py
(if --file is unsupported, pipe the script: colab exec -s touka-t4 < script)

Prints the deployment log tail + final verdict."""
import sys

SCRIPT = r'''
import json, os
log = "/content/deploy.log"
if not os.path.exists(log):
    print("POLL: not started yet")
else:
    txt = open(log).read()
    lines = txt.splitlines()
    print("\n".join(lines[-12:]))
    if "DEPLOYMENT DONE" in txt:
        # final verdict
        ok = ("real generator wired" in txt and
              "chat.completion" in txt and
              "toukatoukatouka" not in txt)
        print("\nVERDICT:", "SUCCESS — real inference confirmed" if ok else "FAILED")
        # metrics + timing if present
        for line in lines:
            if "eval time" in line or "tokens per second" in line:
                print(line)
    else:
        # progress marker
        for line in reversed(lines):
            if line.startswith("==="):
                print("POLL: current phase ->", line)
                break
'''

sys.stdout.write(SCRIPT)