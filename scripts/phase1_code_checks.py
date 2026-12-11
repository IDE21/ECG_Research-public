"""Phase 1 checks on the two CODE-15 signal parts and CODE-test. No model is trained.

Commands:
  inventory  record counts, label counts, recording length and flat leads in the two parts
  rr         RR irregularity of AF labels against normal ECGs
  overlap    near-identical signals between CODE and every other source; caches fingerprints

Usage: python scripts/phase1_code_checks.py <inventory|rr|overlap> <data_dir> <out_dir>
"""
import collections
import json
import pathlib
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase1_signal_checks import (  # noqa: E402
    CONFIRM, IRREGULAR_CV, SEED, SIMILARITY, collect_fingerprints, fingerprint, rr_features,
)

FS = 400
PARTS = ("exams_part0.hdf5", "exams_part1.hdf5")
LABELS = ("AF", "1dAVb", "RBBB", "LBBB", "SB", "ST", "normal_ecg")
LEAD_II = 1
CHUNK = 2000
PARTS_IN_RELEASE = 18


def active_span(record):
    """Return start and stop of the part of a 12-lead record that is not zero padding."""
    used = np.flatnonzero(np.abs(record).sum(axis=1) > 0)
    return (0, 0) if len(used) == 0 else (int(used[0]), int(used[-1]) + 1)


def iter_part(path):
    with h5py.File(path, "r") as handle:
        ids = handle["exam_id"][()]
        for start in range(0, len(ids), CHUNK):
            block = handle["tracings"][start:start + CHUNK]
            for exam_id, record in zip(ids[start:start + CHUNK], block):
                if exam_id != 0:
                    yield int(exam_id), record


def load_table(data):
    return pd.read_csv(data / "code-15" / "exams.csv", index_col="exam_id")


def command_inventory(data, out):
    table = load_table(data)
    rows, lengths = [], collections.Counter()
    flat, nonfinite, unmatched = 0, 0, 0
    for part in PARTS:
        for exam_id, record in iter_part(data / "code-15" / "hdf5" / part):
            if exam_id not in table.index:
                unmatched += 1
                continue
            start, stop = active_span(record)
            size = stop - start
            lengths["7s_band_2800_3000" if 2800 <= size <= 3000 else "10s_band_3900_4096" if size >= 3900 else "other"] += 1
            active = record[start:stop]
            nonfinite += int(not np.isfinite(active).all())
            flat += int(size == 0 or (active.std(axis=0) < 1e-6).any())
            rows.append((exam_id, part))
    chosen = table.loc[[r[0] for r in rows]]
    report = {
        "records_with_signal": len(rows), "not_in_exams_csv": unmatched, "patients": int(chosen.patient_id.nunique()),
        "share_of_release_files": f"{len(PARTS)}/{PARTS_IN_RELEASE}",
        "trace_file_matches": int((chosen.trace_file.values == np.array([r[1] for r in rows])).sum()),
        "labels": {k: int(chosen[k].sum()) for k in LABELS},
        "af_pct": round(float(chosen.AF.mean() * 100), 2),
        "af_pct_full_release": round(float(table.AF.mean() * 100), 2),
        "af_patients": int(chosen.loc[chosen.AF, "patient_id"].nunique()),
        "recording_length_samples_at_400hz": dict(lengths),
        "records_with_a_flat_lead": flat, "records_with_nonfinite_values": nonfinite,
        "age_missing": int(chosen.age.isna().sum()), "sex_missing": int(chosen.is_male.isna().sum()),
    }
    (out / "code15_parts_inventory.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def command_rr(data, out):
    rng = np.random.default_rng(SEED)
    table = load_table(data)
    members = {}
    for part in PARTS:
        with h5py.File(data / "code-15" / "hdf5" / part, "r") as handle:
            ids = handle["exam_id"][()]
        for row, exam_id in enumerate(ids):
            if exam_id != 0 and exam_id in table.index:
                members[int(exam_id)] = (part, row)
    chosen = table.loc[list(members)]
    groups = {"AF": chosen.index[chosen.AF], "normal_ecg": chosen.index[chosen.normal_ecg & ~chosen.AF]}
    results = {}
    for name, pool in groups.items():
        take = pool[rng.choice(len(pool), size=min(800, len(pool)), replace=False)]
        values, failed = [], 0
        for exam_id in take:
            part, row = members[int(exam_id)]
            with h5py.File(data / "code-15" / "hdf5" / part, "r") as handle:
                record = handle["tracings"][row]
            start, stop = active_span(record)
            try:
                feats = rr_features(record[start:stop, LEAD_II], FS)
            except Exception:
                feats = None
            if feats is None:
                failed += 1
            else:
                values.append(feats)
        arr = np.array(values)
        results[name] = {
            "pool": int(len(pool)), "sampled": int(len(take)), "failed": failed,
            "cv_median": round(float(np.median(arr[:, 0])), 4),
            "cv_iqr": [round(float(x), 4) for x in np.percentile(arr[:, 0], [25, 75])],
            "irregular_pct": round(float((arr[:, 0] > IRREGULAR_CV).mean() * 100), 1),
            "heart_rate_median": round(float(np.median(arr[:, 1])), 1),
        }
    results["irregular_threshold_cv"] = IRREGULAR_CV
    (out / "code15_rr_irregularity.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))


def base_fingerprints(data):
    cache = data / "derived" / "fingerprints_base.npz"
    if cache.exists():
        stored = np.load(cache)
        return list(stored["names"]), stored["sources"], stored["vectors"]
    names, sources, vectors, bad = collect_fingerprints(data)
    print("unusable in base sources", dict(bad), flush=True)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, names=np.array(names), sources=sources, vectors=vectors)
    return names, sources, vectors


def code_fingerprints(data):
    names, sources, vectors = [], [], []
    bad = collections.Counter()

    def add(name, source, record):
        start, stop = active_span(record)
        vec = None if stop - start < 2000 else fingerprint(record[start:stop, LEAD_II], FS)
        if vec is None:
            bad[source] += 1
            return
        names.append(name)
        sources.append(source)
        vectors.append(vec)

    for part in PARTS:
        for exam_id, record in iter_part(data / "code-15" / "hdf5" / part):
            add(str(exam_id), "code-15", record)
        print("read", part, len(names), flush=True)
    with h5py.File(data / "code-test" / "extracted" / "data" / "ecg_tracings.hdf5", "r") as handle:
        for index, record in enumerate(handle["tracings"][()]):
            add(f"test_{index}", "code-test", record.astype(np.float32))
    return names, np.array(sources), np.stack(vectors), bad


def command_overlap(data, out):
    base_names, base_sources, base_vectors = base_fingerprints(data)
    code_names, code_sources, code_vectors, bad = code_fingerprints(data)
    names = [str(n) for n in base_names] + code_names
    sources = np.concatenate([base_sources.astype(str), code_sources])
    full = np.concatenate([base_vectors, code_vectors])
    bins = full.reshape(len(full), 10, 50).mean(axis=2)
    bins = bins - bins.mean(axis=1, keepdims=True)
    bins = bins / np.clip(np.linalg.norm(bins, axis=1, keepdims=True), 1e-9, None)
    pairs = []
    for start in range(0, len(bins), 4000):
        sims = bins[start:start + 4000] @ bins.T
        for offset, other in zip(*np.nonzero(sims >= SIMILARITY)):
            first = start + int(offset)
            if int(other) > first and float(full[first] @ full[int(other)]) >= CONFIRM:
                pairs.append((names[first], sources[first], names[int(other)], sources[int(other)],
                              round(float(full[first] @ full[int(other)]), 4)))
        print("scanned", min(start + 4000, len(bins)), "pairs", len(pairs), flush=True)
    table = pd.DataFrame(pairs, columns=["record_a", "source_a", "record_b", "source_b", "correlation"])
    table.to_csv(out / "overlap_pairs_with_code.csv", index=False)

    meta = load_table(data)
    within = table[(table.source_a == "code-15") & (table.source_b == "code-15")]
    same_patient = sum(
        meta.patient_id.get(int(a)) == meta.patient_id.get(int(b)) for a, b in zip(within.record_a, within.record_b)
    )
    test_hits = table[(table.source_a == "code-test") | (table.source_b == "code-test")]
    test_vs_15 = test_hits[(test_hits.source_a == "code-15") | (test_hits.source_b == "code-15")]
    tests_matched = pd.concat([test_vs_15.record_a, test_vs_15.record_b])
    tests_matched = int(tests_matched[tests_matched.str.startswith("test_")].nunique())
    per_pair = collections.Counter(" | ".join(sorted((a, b))) for a, b in zip(table.source_a, table.source_b))
    report = {
        "fingerprints": len(names), "per_source": {k: int(v) for k, v in zip(*np.unique(sources, return_counts=True))},
        "unusable_code": dict(bad), "confirmed_pairs_by_source_pair": dict(per_pair),
        "code15_within_pairs_same_patient": int(same_patient), "code15_within_pairs_total": len(within),
        "code_test_records_matched_in_code15_parts": tests_matched,
        "code15_coverage_note": f"only {len(PARTS)} of {PARTS_IN_RELEASE} signal files were compared",
        "thresholds": {"fingerprint": SIMILARITY, "confirm": CONFIRM}, "basis": "lead II, first 5 s, 100 Hz",
    }
    (out / "overlap_summary_with_code.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


COMMANDS = {"inventory": command_inventory, "rr": command_rr, "overlap": command_overlap}

if __name__ == "__main__":
    data_dir, out_dir = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    COMMANDS[sys.argv[1]](data_dir, out_dir)
