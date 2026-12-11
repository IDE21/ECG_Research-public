"""Compare Challenge 2020 headers with the Challenge 2021 headers whose checksums differ. No model is trained.

The 2021 headers are fetched one by one and accepted only if they match SHA256SUMS.txt.

Usage: python scripts/phase1_challenge_label_versions.py <data_dir> <out_json>
"""
import collections
import concurrent.futures as cf
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.request
import zipfile

DATA = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
STORE = DATA / "challenge-2021" / "changed_headers"
AF, AFL = "164889003", "164890007"

later = {}
with open(DATA / "challenge-2021" / "SHA256SUMS.txt", encoding="utf-8") as handle:
    for line in handle:
        parts = line.split(None, 1)
        if len(parts) == 2:
            later[parts[1].strip().lstrip("*")] = parts[0]


def fetch(rel):
    path = STORE / rel
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == later[rel]:
        return rel
    for attempt in range(6):
        try:
            request = urllib.request.Request(BASE + rel, headers={"User-Agent": "research-data-audit"})
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != later[rel]:
                raise ValueError("checksum mismatch")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return rel
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def comments(text):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^#\s*(\w+):\s*(.*)$", text, re.M)}


def dx_set(fields):
    return {x.strip() for x in fields.get("Dx", "").split(",") if x.strip()}


with zipfile.ZipFile(DATA / "challenge-2020" / "challenge-2020-1.0.2.zip") as archive:
    prefix = archive.namelist()[0].split("/")[0] + "/"
    old = {}
    for name in archive.namelist():
        if re.search(r"/training/(georgia|cpsc_2018|cpsc_2018_extra)/.*\.hea$", name):
            body = archive.read(name)
            key = name[len(prefix):]
            if later.get(key) != hashlib.sha256(body).hexdigest():
                old[key] = body.decode("utf-8", "replace")

failed = []
with cf.ThreadPoolExecutor(8) as pool:
    futures = {pool.submit(fetch, rel): rel for rel in old}
    for future in cf.as_completed(futures):
        try:
            future.result()
        except Exception as exc:
            failed.append((futures[future], str(exc)))

report = collections.defaultdict(collections.Counter)
for rel, text in old.items():
    path = STORE / rel
    if not path.exists():
        continue
    group = rel.split("/")[1]
    a, b = comments(text), comments(path.read_text(encoding="utf-8", errors="replace"))
    bucket = report[group]
    bucket["compared"] += 1
    for key in sorted(set(a) | set(b)):
        if key != "Dx" and a.get(key) != b.get(key):
            bucket[f"changed_{key}"] += 1
    x, y = dx_set(a), dx_set(b)
    bucket["changed_Dx"] += x != y
    bucket["AF_added"] += AF in y and AF not in x
    bucket["AF_removed"] += AF in x and AF not in y
    bucket["AFL_added"] += AFL in y and AFL not in x
    bucket["AFL_removed"] += AFL in x and AFL not in y

result = {"changed_headers": len(old), "failed": failed[:5], "failed_count": len(failed), "groups": report}
OUT.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=1))
