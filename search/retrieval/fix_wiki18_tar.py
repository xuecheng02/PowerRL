"""The HF file PeterJinGo/wiki-18-corpus/wiki-18.jsonl.gz is a gzipped *tar* (one member: wiki_dump.jsonl). `gzip -dc` therefore
leaves a 512-byte tar header glued to the first record and NUL padding after the last one. This strips both in place-safe
fashion (writes <path>.fixed then renames) and verifies: line count == --expect (index size), first/last lines parse as JSON.
    python retrieval/fix_wiki18_tar.py $POWERRL_WORK/retrieval/wiki18_e5/wiki-18.jsonl --expect 21015324
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--expect", type=int, default=21015324)
a = ap.parse_args(); p = a.path
with open(p, "rb") as f:
    head = f.read(512)
if head.startswith(b"{"):
    print("already a plain jsonl (no tar header)"); start = 0
else:
    assert b"jsonl" in head and head[257:262] == b"ustar", f"unexpected header: {head[:80]!r}"
    start = 512
    print("tar header found:", head[:60])
tmp = p + ".fixed"; n = 0; last = b""
with open(p, "rb") as f, open(tmp, "wb") as out:
    f.seek(start)
    buf = b""
    while True:
        chunk = f.read(64 << 20)
        if not chunk:
            break
        buf += chunk
        lines = buf.split(b"\n"); buf = lines.pop()
        for ln in lines:
            if not ln or ln.strip(b"\x00") == b"":
                continue
            ln = ln.rstrip(b"\x00")
            out.write(ln + b"\n"); n += 1; last = ln
    tail = buf.strip(b"\x00")
    if tail:
        out.write(tail + b"\n"); n += 1; last = tail
print("records written:", n)
json.loads(last.decode("utf-8", errors="replace"))
with open(tmp, "rb") as f:
    first = f.readline()
json.loads(first.decode("utf-8", errors="replace")); print("first:", first[:100]); print("last:", last[:100])
if a.expect and n != a.expect:
    print(f"ERROR: expected {a.expect} records, got {n}"); sys.exit(1)
os.replace(tmp, p); print("fixed in place:", p)
