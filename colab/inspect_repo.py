#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inspect the official LookAtMyQuant model repo (R1 unlock) — metadata only.

Downloads NOTHING to this machine; runs entirely inside a Colab CPU VM.
Fetches only: file list, sizes, and the config/tokenizer JSONs (a few KB).
This answers the questions that decide the whole memory plan:
  - real KV head count (the 1.5 vs 6.0 GiB 128K question)
  - layer count, hidden size, head dim
  - quantization format actually shipped (K8V4? trellis codebook? safetensors dtypes)
  - split.json / cold.bin reality vs our DRAFT spec

Usage: colab run --session touka-meta --timeout 300 colab/inspect_repo.py
"""
import json
import os
import subprocess
import sys
import urllib.request

REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"
API = f"https://huggingface.co/api/models/{REPO}"


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "touka-engine-inspect/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    print(f"== inspecting {REPO} ==", flush=True)

    # 1) model metadata (file list, sizes, tags)
    meta = json.loads(fetch(API))
    print("\n-- model card meta --")
    for k in ("sha", "lastModified", "downloads", "tags", "pipeline_tag"):
        if k in meta:
            print(f"{k}: {meta[k]}")

    files = meta.get("siblings", [])
    print(f"\n-- file list ({len(files)} entries) --")
    total = 0
    for f in files:
        name = f.get("rfilename", "?")
        size = f.get("size")
        if size:
            total += size
            print(f"  {name:60s} {size:>14,d} bytes")
        else:
            print(f"  {name:60s} (no size listed)")
    print(f"  TOTAL: {total:,d} bytes = {total / 2**30:.2f} GiB")

    # 2) fetch the small config-ish files in full
    interesting = [
        n.get("rfilename") for n in files
        if n.get("rfilename", "").endswith((".json", ".txt", ".model", ".jinja"))
        and (n.get("size") or 0) < 10 * 1024 * 1024
    ]
    for name in interesting:
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        try:
            data = fetch(url)
        except Exception as e:  # noqa: BLE001
            print(f"\n!! {name}: {e}")
            continue
        print(f"\n-- {name} ({len(data)} bytes) --")
        try:
            j = json.loads(data)
            print(json.dumps(j, indent=2, ensure_ascii=False)[:6000])
        except Exception:  # noqa: BLE001
            print(data[:3000].decode("utf-8", "replace"))

    # 3) safetensors header (first 8 bytes = header len, then JSON) for weight files
    st_files = [n.get("rfilename") for n in files
                if n.get("rfilename", "").endswith(".safetensors")]
    for name in st_files[:3]:
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "touka/1.0",
                                                       "Range": "bytes=0-1048575"})
            with urllib.request.urlopen(req, timeout=120) as r:
                head = r.read(1048576)
            import struct
            (hlen,) = struct.unpack("<Q", head[:8])
            hdr = json.loads(head[8:8 + min(hlen, 1048576 - 8)])
            print(f"\n-- safetensors header: {name} (header_len={hlen}) --")
            # summarize: dtype histogram + a few tensor names
            dtypes = {}
            shapes = {}
            for tname, tinfo in hdr.items():
                if tname == "__metadata__":
                    print(f"  __metadata__: {tinfo}")
                    continue
                dt = tinfo.get("dtype", "?")
                dtypes[dt] = dtypes.get(dt, 0) + 1
                if len(shapes) < 40:
                    shapes[tname] = tinfo.get("shape")
            print(f"  dtype histogram: {dtypes}")
            print(f"  tensor count: {sum(dtypes.values())}")
            for t, s in list(shapes.items())[:40]:
                print(f"    {t}: {s}")
        except Exception as e:  # noqa: BLE001
            print(f"\n!! safetensors {name}: {e}")

    print("\n== inspection complete ==", flush=True)


if __name__ == "__main__":
    main()
