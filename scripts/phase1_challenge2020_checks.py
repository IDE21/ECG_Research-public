"""Phase 1 checks on the Georgia and CPSC records of Challenge 2020. No model is trained.

Commands:
  audit    verify checksums, count labels and demographics, measure RR irregularity
  overlap  lead II screen across all sources, then a twelve-lead decision on every match

Usage: python scripts/phase1_challenge2020_checks.py <audit|overlap> <data_dir> <out_dir>
"""
import collections
import hashlib
import io
import json
import pathlib
import re
import sys
import tarfile
import zipfile

import h5py
import numpy as np
import pandas as pd
import scipy.io

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase1_adjudicate_overlap import MIN_CORR, MIN_LEADS, load_records, window  # noqa: E402
from phase1_code_checks import base_fingerprints, code_fingerprints, load_table  # noqa: E402
from phase1_signal_checks import CONFIRM, IRREGULAR_CV, SEED, SIMILARITY, fingerprint, rr_features  # noqa: E402

GROUPS = ("georgia", "cpsc_2018", "cpsc_2018_extra")
ARCHIVE = "challenge-2020/challenge-2020-1.0.2.zip"
CODES = {
    "AF": {"164889003"}, "AFL": {"164890007"}, "SR": {"426783006"}, "LBBB": {"164909002", "733534002"},
    "RBBB": {"59118001", "713427006"}, "IAVB": {"270492004"},
}
FS = 500
TEN_SECONDS = 5000


def group_of(name):
    found = re.search(r"/training/([^/]+)/", name)
    return found.group(1) if found and found.group(1) in GROUPS else None


def read_lead_matrix(archive, hea_name):
    return scipy.io.loadmat(io.BytesIO(archive.read(hea_name[:-4] + ".mat")))["val"].astype(np.float32)


def parse_header(text):
    def field(key):
        found = re.search(rf"#\s*{key}:\s*(.*)", text)
        return found.group(1).strip() if found else ""

    first = text.split("\n", 1)[0].split()
    try:
        age = float(field("Age"))
    except ValueError:
        age = float("nan")
    return {
        "fs": int(first[2]), "samples": int(first[3]), "age": age, "sex": field("Sex").lower(),
        "dx": {x.strip() for x in field("Dx").split(",") if x.strip()},
    }


def index_archive(archive):
    rows = []
    for name in archive.namelist():
        group = group_of(name)
        if group and name.endswith(".hea"):
            rows.append({"group": group, "hea": name, "record": pathlib.Path(name).stem,
                         **parse_header(archive.read(name).decode("utf-8", "replace"))})
    return pd.DataFrame(rows)


def verify(archive, data):
    prefix = archive.namelist()[0].split("/")[0] + "/"
    own = {}
    for line in archive.read(prefix + "SHA256SUMS.txt").decode().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            own[parts[1].strip().lstrip("*")] = parts[0]
    later = {}
    with open(data / "challenge-2021" / "SHA256SUMS.txt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split(None, 1)
            if len(parts) == 2:
                later[parts[1].strip().lstrip("*")] = parts[0]
    tally = collections.Counter()
    for name in archive.namelist():
        if group_of(name) and name.endswith((".hea", ".mat")):
            key = name[len(prefix):]
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            tally["files"] += 1
            tally["match_own_list"] += own.get(key) == digest
            tally["missing_from_own_list"] += key not in own
            if key in later:
                tally["present_in_2021_list"] += 1
                tally["match_2021_list"] += later[key] == digest
    return dict(tally)


def command_audit(data, out):
    rng = np.random.default_rng(SEED)
    with zipfile.ZipFile(data / ARCHIVE) as archive:
        report = {"checksums": verify(archive, data)}
        print(report, flush=True)
        index = index_archive(archive)
        for group, part in index.groupby("group"):
            entry = {
                "records": len(part), "sampling_rates": {int(k): int(v) for k, v in part.fs.value_counts().items()},
                "seconds_min_median_max": [round(float(x) / FS, 1) for x in (part.samples.min(), part.samples.median(), part.samples.max())],
                "exactly_10s": int((part.samples == TEN_SECONDS).sum()),
                "age_missing": int((~np.isfinite(part.age) | (part.age < 0)).sum()),
                "sex_missing": int((~part.sex.isin(["male", "female", "m", "f"])).sum()),
                "no_diagnosis": int((part.dx.map(len) == 0).sum()),
            }
            for label, codes in CODES.items():
                entry[label] = int(part.dx.map(lambda d: bool(codes & d)).sum())
            entry["AF_pct"] = round(100 * entry["AF"] / len(part), 2)
            for label in ("AF", "AFL", "SR"):
                pool = part[part.dx.map(lambda d: bool(CODES[label] & d))]
                if len(pool) == 0:
                    continue
                take = rng.choice(len(pool), size=min(800, len(pool)), replace=False)
                values, failed = [], 0
                for hea in pool.iloc[take].hea:
                    try:
                        feats = rr_features(read_lead_matrix(archive, hea)[1, :TEN_SECONDS] / 1000.0, FS)
                    except Exception:
                        feats = None
                    if feats is None:
                        failed += 1
                    else:
                        values.append(feats)
                arr = np.array(values)
                entry[f"rr_{label}"] = {
                    "sampled": int(len(take)), "failed": failed, "cv_median": round(float(np.median(arr[:, 0])), 4),
                    "irregular_pct": round(float((arr[:, 0] > IRREGULAR_CV).mean() * 100), 1),
                }
            report[group] = entry
    report["irregular_threshold_cv"] = IRREGULAR_CV
    (out / "challenge2020_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def challenge_fingerprints(data):
    names, sources, vectors = [], [], []
    bad = collections.Counter()
    with zipfile.ZipFile(data / ARCHIVE) as archive:
        for row in index_archive(archive).itertuples():
            try:
                vec = fingerprint(read_lead_matrix(archive, row.hea)[1], FS)
            except Exception:
                vec = None
            if vec is None:
                bad[row.group] += 1
                continue
            names.append(row.record)
            sources.append(row.group)
            vectors.append(vec)
    return names, np.array(sources), np.stack(vectors), bad


def screen(names, sources, full):
    bins = full.reshape(len(full), 10, 50).mean(axis=2)
    bins = bins - bins.mean(axis=1, keepdims=True)
    bins = bins / np.clip(np.linalg.norm(bins, axis=1, keepdims=True), 1e-9, None)
    pairs = []
    for start in range(0, len(bins), 4000):
        sims = bins[start:start + 4000] @ bins.T
        for offset, other in zip(*np.nonzero(sims >= SIMILARITY)):
            first = start + int(offset)
            if int(other) > first and float(full[first] @ full[int(other)]) >= CONFIRM:
                pairs.append((names[first], sources[first], names[int(other)], sources[int(other)]))
    return pd.DataFrame(pairs, columns=["record_a", "source_a", "record_b", "source_b"])


def load_extra(data, wanted):
    records = {}
    chosen = {n for s, n in wanted if s in GROUPS}
    if chosen:
        with zipfile.ZipFile(data / ARCHIVE) as archive:
            for row in index_archive(archive).itertuples():
                if row.record in chosen:
                    records[(row.group, row.record)] = window(read_lead_matrix(archive, row.hea), FS)
    sph = {n for s, n in wanted if s == "sph"}
    if sph:
        with tarfile.open(data / "sph" / "records.tar.gz", "r:*") as archive:
            for member in archive:
                stem = pathlib.Path(member.name).stem
                if member.name.endswith(".h5") and stem in sph:
                    with h5py.File(io.BytesIO(archive.extractfile(member).read()), "r") as handle:
                        records[("sph", stem)] = window(handle["ecg"][()], 500)
    return records


def command_overlap(data, out):
    base_names, base_sources, base_vectors = base_fingerprints(data)
    code_names, code_sources, code_vectors, _ = code_fingerprints(data)
    extra_names, extra_sources, extra_vectors, bad = challenge_fingerprints(data)
    names = [str(x) for x in base_names] + code_names + extra_names
    sources = np.concatenate([base_sources.astype(str), code_sources, extra_sources])
    full = np.concatenate([base_vectors, code_vectors, extra_vectors])
    print("fingerprints", len(names), flush=True)
    pairs = screen(names, sources, full)
    wanted = set(zip(pairs.source_a, pairs.record_a)) | set(zip(pairs.source_b, pairs.record_b))
    records = load_records(data, {x for x in wanted if x[0] not in GROUPS and x[0] != "sph"})
    records.update(load_extra(data, {x for x in wanted if x[0] in GROUPS or x[0] == "sph"}))
    rows = []
    for row in pairs.itertuples():
        a, b = records[(row.source_a, row.record_a)], records[(row.source_b, row.record_b)]
        valid = ~(np.isnan(a).any(axis=1) | np.isnan(b).any(axis=1))
        corr = (a[valid] * b[valid]).sum(axis=1)
        rows.append({"valid_leads": int(valid.sum()), "min_corr": float(corr.min()) if valid.any() else np.nan})
    result = pd.concat([pairs, pd.DataFrame(rows)], axis=1)
    result["confirmed"] = (result.valid_leads >= MIN_LEADS) & (result.min_corr >= MIN_CORR)
    result["pair"] = [" | ".join(sorted(x)) for x in zip(result.source_a, result.source_b)]
    result.to_csv(out / "overlap_all_sources.csv", index=False)

    code_ids = load_table(data).patient_id
    sph_ids = pd.read_csv(data / "sph" / "metadata.csv").set_index("ECG_ID").Patient_ID
    summary = {}
    for name, part in result.groupby("pair"):
        kept = part[part.confirmed]
        entry = {"lead_ii_matches": len(part), "confirmed_12_lead": len(kept)}
        if name == "code-15 | code-15":
            entry["confirmed_same_patient"] = int(sum(code_ids[int(a)] == code_ids[int(b)] for a, b in zip(kept.record_a, kept.record_b)))
        if name == "sph | sph":
            entry["confirmed_same_patient"] = int(sum(sph_ids[a] == sph_ids[b] for a, b in zip(kept.record_a, kept.record_b)))
        summary[name] = entry
    report = {
        "fingerprints": len(names), "per_source": {k: int(v) for k, v in zip(*np.unique(sources, return_counts=True))},
        "unusable_challenge": dict(bad), "limits": {"min_leads": MIN_LEADS, "min_corr": MIN_CORR}, "by_source_pair": summary,
    }
    (out / "overlap_all_sources_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


COMMANDS = {"audit": command_audit, "overlap": command_overlap}

if __name__ == "__main__":
    data_dir, out_dir = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    COMMANDS[sys.argv[1]](data_dir, out_dir)
