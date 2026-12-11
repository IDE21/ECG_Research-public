"""Separate the combined Chapman-Shaoxing/Ningbo release using the official Challenge 2021 file lists.

Reports AF and atrial-flutter label counts and exact signal duplicates. No model is trained.

Usage: python scripts/phase1_chapman_ningbo.py <data_dir> <out_json>
"""
import collections
import json
import pathlib
import re
import sys
import zipfile

DATA = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
AF, AFL = "164889003", "164890007"

groups = {}
with open(DATA / "challenge-2021" / "SHA256SUMS.txt", encoding="utf-8") as handle:
    for line in handle:
        match = re.search(r"training/(chapman_shaoxing|ningbo)/g\d+/(\w+)\.hea", line)
        if match:
            groups[match.group(2)] = match.group(1)

counts = collections.defaultdict(collections.Counter)
signals = collections.defaultdict(list)
with zipfile.ZipFile(DATA / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
    for info in archive.infolist():
        name = info.filename.rsplit("/", 1)[-1]
        if name.endswith(".mat"):
            signals[(info.CRC, info.file_size)].append(name[:-4])
        elif name.endswith(".hea"):
            group = groups.get(name[:-4], "not_in_challenge")
            text = archive.read(info).decode("utf-8", "replace")
            found = re.search(r"#\s*Dx:\s*(.*)", text)
            dx = {x.strip() for x in found.group(1).split(",")} if found else set()
            bucket = counts[group]
            bucket["records"] += 1
            bucket["AF"] += AF in dx
            bucket["AFL"] += AFL in dx
            bucket["AF_or_AFL"] += bool({AF, AFL} & dx)

duplicates = [v for v in signals.values() if len(v) > 1]
report = {
    "groups": {
        k: dict(v) | {f"{x}_pct": round(100 * v[x] / v["records"], 2) for x in ("AF", "AFL", "AF_or_AFL")}
        for k, v in counts.items()
    },
    "exact_duplicate_signal_pairs": len(duplicates),
    "duplicate_pairs_across_chapman_and_ningbo": sum(
        1 for v in duplicates if len({groups.get(x, "unknown") for x in v}) > 1
    ),
    "duplicate_examples": duplicates[:3],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=1))
