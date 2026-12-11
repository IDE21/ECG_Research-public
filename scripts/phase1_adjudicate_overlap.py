"""Re-examine every lead II match that involves CODE using all twelve leads. No model is trained.

A pair is a confirmed duplicate only if at least MIN_LEADS leads are non-flat in both records and every such
lead correlates at MIN_CORR or above. Both limits were fixed before this script was first run.

Usage: python scripts/phase1_adjudicate_overlap.py <data_dir> <out_dir>
"""
import collections
import json
import pathlib
import sys
import zipfile

import h5py
import numpy as np
import pandas as pd
import scipy.signal

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase1_code_checks import FS, PARTS, active_span, load_table  # noqa: E402
from phase1_signal_checks import FS_CN, challenge_groups, cn_index, cn_signal  # noqa: E402

MIN_LEADS = 8
MIN_CORR = 0.95
CODE_SOURCES = {"code-15", "code-test"}


def window(record_12_by_n, fs):
    """Return twelve leads of the first 5 s at 100 Hz, z-scored, with NaN for flat leads."""
    out = []
    for lead in record_12_by_n:
        short = scipy.signal.resample_poly(lead.astype(np.float64), 100, fs)[:500]
        short = short - short.mean()
        norm = np.linalg.norm(short)
        out.append(short / norm if norm > 1e-6 and short.std() > 1e-6 else np.full(500, np.nan))
    return np.stack(out)


def spike_share(vector):
    """Share of signal energy held by the five largest samples of a z-scored lead."""
    energy = np.nan_to_num(vector) ** 2
    return float(np.sort(energy)[-5:].sum() / max(energy.sum(), 1e-12))


def load_records(data, wanted):
    records = {}
    code15 = {n for s, n in wanted if s == "code-15"}
    for part in PARTS:
        with h5py.File(data / "code-15" / "hdf5" / part, "r") as handle:
            ids = handle["exam_id"][()]
            for row in np.flatnonzero(np.isin(ids, [int(x) for x in code15])):
                record = handle["tracings"][int(row)]
                start, stop = active_span(record)
                records[("code-15", str(ids[row]))] = window(record[start:stop].T, FS)
    with h5py.File(data / "code-test" / "extracted" / "data" / "ecg_tracings.hdf5", "r") as handle:
        for source, name in wanted:
            if source == "code-test":
                record = handle["tracings"][int(name.split("_")[1])]
                start, stop = active_span(record)
                records[(source, name)] = window(record[start:stop].T, FS)
    with zipfile.ZipFile(data / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
        index = {pathlib.Path(n).stem: n for n in archive.namelist() if "/records500/" in n and n.endswith(".dat")}
        for source, name in wanted:
            if source == "ptb-xl":
                signal = np.frombuffer(archive.read(index[name]), dtype=np.int16).reshape(-1, 12)
                records[(source, name)] = window(signal.T, 500)
    cn_wanted = {n: s for s, n in wanted if s in ("chapman_shaoxing", "ningbo")}
    if cn_wanted:
        with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
            table = cn_index(archive, challenge_groups(data)).set_index("record")
            for name, source in cn_wanted.items():
                records[(source, name)] = window(cn_signal(archive, table.loc[name, "hea"]), FS_CN)
    return records


def main(data, out):
    pairs = pd.read_csv(out / "overlap_pairs_with_code.csv", dtype={"record_a": str, "record_b": str})
    pairs = pairs[pairs.source_a.isin(CODE_SOURCES) | pairs.source_b.isin(CODE_SOURCES)].reset_index(drop=True)
    wanted = set(zip(pairs.source_a, pairs.record_a)) | set(zip(pairs.source_b, pairs.record_b))
    records = load_records(data, wanted)
    rows = []
    for row in pairs.itertuples():
        a, b = records[(row.source_a, row.record_a)], records[(row.source_b, row.record_b)]
        valid = ~(np.isnan(a).any(axis=1) | np.isnan(b).any(axis=1))
        corr = (a[valid] * b[valid]).sum(axis=1)
        rows.append({
            "valid_leads": int(valid.sum()), "min_corr": float(corr.min()) if valid.any() else np.nan,
            "median_corr": float(np.median(corr)) if valid.any() else np.nan,
            "spike_share_a": spike_share(a[1]), "spike_share_b": spike_share(b[1]),
        })
    result = pd.concat([pairs, pd.DataFrame(rows)], axis=1)
    result["confirmed"] = (result.valid_leads >= MIN_LEADS) & (result.min_corr >= MIN_CORR)
    result["pair"] = [" | ".join(sorted(x)) for x in zip(result.source_a, result.source_b)]
    result.to_csv(out / "overlap_adjudicated_code.csv", index=False)

    meta = load_table(data)
    def same_patient(frame):
        inside = frame[frame.pair == "code-15 | code-15"]
        return int(sum(meta.patient_id[int(a)] == meta.patient_id[int(b)] for a, b in zip(inside.record_a, inside.record_b)))

    confirmed = result[result.confirmed]
    report = {"limits": {"min_leads": MIN_LEADS, "min_corr": MIN_CORR}, "pairs_examined": len(result), "by_source_pair": {}}
    for name, part in result.groupby("pair"):
        kept = part[part.confirmed]
        report["by_source_pair"][name] = {
            "lead_ii_matches": len(part), "confirmed_12_lead": len(kept),
            "median_of_median_corr": round(float(part.median_corr.median()), 3),
            "spike_share_median_rejected": None if part.confirmed.all() else round(float(part[~part.confirmed].spike_share_a.median()), 3),
            "spike_share_median_confirmed": None if kept.empty else round(float(kept.spike_share_a.median()), 3),
        }
    partners = collections.Counter(list(zip(result.source_a, result.record_a)) + list(zip(result.source_b, result.record_b)))
    report["largest_number_of_partners_for_one_record"] = max(partners.values())
    report["records_with_ten_or_more_partners"] = sum(v >= 10 for v in partners.values())
    report["code15_within_confirmed"] = int((confirmed.pair == "code-15 | code-15").sum())
    report["code15_within_confirmed_same_patient"] = same_patient(confirmed)
    tests = pd.concat([confirmed[confirmed.source_a == "code-test"].record_a, confirmed[confirmed.source_b == "code-test"].record_b])
    report["code_test_records_with_confirmed_match"] = int(tests.nunique())
    (out / "overlap_adjudication_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
