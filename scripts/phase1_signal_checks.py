"""Phase 1 signal checks that use no labels for modelling and train no model.

Commands:
  rr       RR irregularity of AF and flutter labels in Chapman and Ningbo
  overlap  near-identical signals within and across sources
  pilot    feasibility of one delineation tool on a fixed sample per source

Usage: python scripts/phase1_signal_checks.py <rr|overlap|pilot> <data_dir> <out_dir>
"""
import collections
import io
import json
import pathlib
import re
import sys
import tarfile
import warnings
import zipfile

import h5py
import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy.io
import scipy.signal

warnings.filterwarnings("ignore")

SEED = 42
FS_CN = 500
AF, AFL, SR = "164889003", "164890007", "426783006"
IRREGULAR_CV = 0.10  # fixed before running: RR coefficient of variation above this counts as irregular
SIMILARITY = 0.995  # fingerprint correlation that triggers a full comparison
CONFIRM = 0.98  # full-length correlation that confirms an overlap


def challenge_groups(data):
    groups = {}
    with open(data / "challenge-2021" / "SHA256SUMS.txt", encoding="utf-8") as handle:
        for line in handle:
            match = re.search(r"training/(chapman_shaoxing|ningbo)/g\d+/(\w+)\.hea", line)
            if match:
                groups[match.group(2)] = match.group(1)
    return groups


def cn_index(archive, groups):
    rows = []
    for info in archive.infolist():
        name = info.filename.rsplit("/", 1)[-1]
        if not name.endswith(".hea"):
            continue
        text = archive.read(info).decode("utf-8", "replace")
        found = re.search(r"#\s*Dx:\s*(.*)", text)
        dx = {x.strip() for x in found.group(1).split(",")} if found else set()
        rows.append({"record": name[:-4], "hea": info.filename, "group": groups.get(name[:-4], "unknown"), "dx": dx})
    return pd.DataFrame(rows)


def cn_signal(archive, hea_name):
    return scipy.io.loadmat(io.BytesIO(archive.read(hea_name[:-4] + ".mat")))["val"].astype(np.float32)


def rr_features(lead, fs):
    cleaned = nk.ecg_clean(lead, sampling_rate=fs)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
    peaks = np.asarray(info["ECG_R_Peaks"])
    if len(peaks) < 5:
        return None
    rr = np.diff(peaks) / fs
    return float(np.std(rr) / np.mean(rr)), float(60 / np.mean(rr)), len(peaks)


def command_rr(data, out):
    rng = np.random.default_rng(SEED)
    groups = challenge_groups(data)
    results = {}
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        index = cn_index(archive, groups)
        selectors = {
            "chapman_AF": ("chapman_shaoxing", AF), "chapman_AFL": ("chapman_shaoxing", AFL),
            "ningbo_AFL": ("ningbo", AFL), "chapman_sinus": ("chapman_shaoxing", SR), "ningbo_sinus": ("ningbo", SR),
        }
        for label, (group, code) in selectors.items():
            pool = index[(index.group == group) & index.dx.map(lambda d: code in d)]
            take = rng.choice(len(pool), size=min(800, len(pool)), replace=False)
            values, failed = [], 0
            for hea in pool.iloc[take].hea:
                try:
                    feats = rr_features(cn_signal(archive, hea)[1] / 1000.0, FS_CN)
                except Exception:
                    feats = None
                if feats is None:
                    failed += 1
                else:
                    values.append(feats)
            arr = np.array(values)
            results[label] = {
                "pool": len(pool), "sampled": int(len(take)), "failed": failed,
                "cv_median": round(float(np.median(arr[:, 0])), 4),
                "cv_iqr": [round(float(x), 4) for x in np.percentile(arr[:, 0], [25, 75])],
                "irregular_pct": round(float((arr[:, 0] > IRREGULAR_CV).mean() * 100), 1),
                "heart_rate_median": round(float(np.median(arr[:, 1])), 1),
            }
    results["irregular_threshold_cv"] = IRREGULAR_CV
    (out / "rr_irregularity.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))


def fingerprint(lead, fs):
    """Return a z-scored 5-second lead II at 100 Hz, or None for a flat or short signal."""
    target = scipy.signal.resample_poly(lead, 100, fs)[:500]
    if len(target) < 500:
        return None
    target = target - target.mean()
    norm = np.linalg.norm(target)
    if norm < 1e-6 or np.std(target) < 1e-6:
        return None
    return (target / norm).astype(np.float32)


def collect_fingerprints(data):
    names, sources, vectors = [], [], []
    bad = collections.Counter()

    def add(name, source, lead, fs):
        vec = fingerprint(lead, fs)
        if vec is None:
            bad[source] += 1
            return
        names.append(name)
        sources.append(source)
        vectors.append(vec)

    groups = challenge_groups(data)
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        index = cn_index(archive, groups)
        for row in index.itertuples():
            try:
                add(row.record, row.group, cn_signal(archive, row.hea)[1], FS_CN)
            except Exception:
                bad[row.group + "_read_error"] += 1
    print("chapman/ningbo read", len(names), flush=True)

    with tarfile.open(data / "sph" / "records.tar.gz", "r:*") as archive:
        for member in archive:
            if not member.name.endswith(".h5"):
                continue
            payload = archive.extractfile(member).read()
            with h5py.File(io.BytesIO(payload), "r") as handle:
                signal = handle["ecg"][()]
            add(pathlib.Path(member.name).stem, "sph", signal[1].astype(np.float32), 500)
    print("sph done, total", len(names), flush=True)

    with zipfile.ZipFile(data / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
        for info in archive.infolist():
            if "/records500/" in info.filename and info.filename.endswith(".dat"):
                signal = np.frombuffer(archive.read(info), dtype=np.int16).reshape(-1, 12)
                add(pathlib.Path(info.filename).stem, "ptb-xl", signal[:, 1].astype(np.float32), 500)
    print("ptb-xl done, total", len(names), flush=True)
    return names, np.array(sources), np.stack(vectors), bad


def command_overlap(data, out):
    names, sources, full, bad = collect_fingerprints(data)
    bins = full.reshape(len(full), 10, 50).mean(axis=2)
    bins = bins - bins.mean(axis=1, keepdims=True)
    bins = bins / np.clip(np.linalg.norm(bins, axis=1, keepdims=True), 1e-9, None)
    pairs = []
    for start in range(0, len(bins), 4000):
        sims = bins[start:start + 4000] @ bins.T
        for offset, other in zip(*np.nonzero(sims >= SIMILARITY)):
            first = start + int(offset)
            if int(other) > first:
                corr = float(full[first] @ full[int(other)])
                if corr >= CONFIRM:
                    pairs.append((names[first], str(sources[first]), names[int(other)], str(sources[int(other)]), round(corr, 4)))
        print("scanned", min(start + 4000, len(bins)), "pairs", len(pairs), flush=True)
    table = pd.DataFrame(pairs, columns=["record_a", "source_a", "record_b", "source_b", "correlation"])
    table.to_csv(out / "overlap_pairs.csv", index=False)
    summary = collections.Counter(" | ".join(sorted(p[1::2][:2])) for p in pairs)
    report = {
        "fingerprints": len(names), "per_source": {k: int(v) for k, v in zip(*np.unique(sources, return_counts=True))},
        "unusable": dict(bad), "confirmed_pairs_by_source_pair": dict(summary),
        "thresholds": {"fingerprint": SIMILARITY, "confirm": CONFIRM}, "basis": "lead II, first 5 s, 100 Hz",
    }
    (out / "overlap_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


MEASURE_LIMITS = {"HR": (30, 220), "QRS": (40, 250), "QT": (200, 700), "PR": (60, 400)}


def delineate(lead, fs):
    cleaned = nk.ecg_clean(lead, sampling_rate=fs)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
    peaks = np.asarray(info["ECG_R_Peaks"])
    if len(peaks) < 4:
        return {k: np.nan for k in MEASURE_LIMITS}
    _, waves = nk.ecg_delineate(cleaned, info, sampling_rate=fs, method="dwt")
    arr = lambda key: np.asarray(waves[key], dtype=float)
    to_ms = 1000.0 / fs
    with np.errstate(all="ignore"):
        qrs = np.nanmedian(arr("ECG_R_Offsets") - arr("ECG_R_Onsets")) * to_ms
        qt = np.nanmedian(arr("ECG_T_Offsets") - arr("ECG_R_Onsets")) * to_ms
        pr = np.nanmedian(arr("ECG_R_Onsets") - arr("ECG_P_Onsets")) * to_ms
    return {"HR": 60.0 * fs / np.mean(np.diff(peaks)), "QRS": qrs, "QT": qt, "PR": pr}


def pilot_samples(data, rng):
    groups = challenge_groups(data)
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        index = cn_index(archive, groups)
        for group in ("chapman_shaoxing", "ningbo"):
            pool = index[index.group == group]
            for row in pool.iloc[rng.choice(len(pool), 300, replace=False)].itertuples():
                yield group, cn_signal(archive, row.hea)[1] / 1000.0, FS_CN, bool({AF, AFL} & row.dx)

    meta = pd.read_csv(data / "sph" / "metadata.csv").set_index("ECG_ID")
    wanted = set(meta.index[rng.choice(len(meta), 300, replace=False)])
    with tarfile.open(data / "sph" / "records.tar.gz", "r:*") as archive:
        for member in archive:
            stem = pathlib.Path(member.name).stem
            if stem in wanted:
                with h5py.File(io.BytesIO(archive.extractfile(member).read()), "r") as handle:
                    lead = handle["ecg"][()][1].astype(np.float32)
                codes = {x.split("+")[0].strip() for x in str(meta.loc[stem, "AHA_Code"]).split(";")}
                yield "sph", lead, 500, bool(codes & {"50", "51"})

    with zipfile.ZipFile(data / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
        names = archive.namelist()
        df = pd.read_csv(archive.open(next(n for n in names if n.endswith("ptbxl_database.csv"))))
        root = next(n for n in names if n.endswith("ptbxl_database.csv")).rsplit("/", 1)[0]
        for row in df.iloc[rng.choice(len(df), 300, replace=False)].itertuples():
            raw = archive.read(f"{root}/{row.filename_hr}.dat")
            lead = np.frombuffer(raw, dtype=np.int16).reshape(-1, 12)[:, 1].astype(np.float32) / 1000.0
            yield "ptb-xl", lead, 500, ("AFIB" in row.scp_codes) or ("AFLT" in row.scp_codes)


def command_pilot(data, out):
    rng = np.random.default_rng(SEED)
    rows = []
    for source, lead, fs, is_af in pilot_samples(data, rng):
        try:
            values = delineate(lead, fs)
        except Exception:
            values = {k: np.nan for k in MEASURE_LIMITS}
        rows.append({"source": source, "af_or_afl": is_af, **values})
    df = pd.DataFrame(rows)
    report = {}
    for source, part in df.groupby("source"):
        entry = {"n": len(part), "af_or_afl_n": int(part.af_or_afl.sum())}
        for key, (low, high) in MEASURE_LIMITS.items():
            valid = part[key].between(low, high)
            entry[key + "_failure_pct"] = round(float((~valid).mean() * 100), 1)
            entry[key + "_median"] = None if valid.sum() == 0 else round(float(part.loc[valid, key].median()), 1)
            if part.af_or_afl.sum():
                entry[key + "_failure_pct_af"] = round(float((~valid[part.af_or_afl]).mean() * 100), 1)
                entry[key + "_failure_pct_other"] = round(float((~valid[~part.af_or_afl]).mean() * 100), 1)
        report[source] = entry
    (out / "pilot_delineation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


COMMANDS = {"rr": command_rr, "overlap": command_overlap, "pilot": command_pilot}

if __name__ == "__main__":
    data_dir, out_dir = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    COMMANDS[sys.argv[1]](data_dir, out_dir)
