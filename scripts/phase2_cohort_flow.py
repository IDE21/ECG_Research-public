"""Apply the pre-specified AF cohort rules to every source and report counts only. No model is trained.

Rules, in order: at least 7 s of active signal; no flat lead in the central 7 s; atrial flutter without AF removed;
AF labelled together with a sinus statement removed; duplicate groups with discordant AF labels removed.

Usage: python scripts/phase2_cohort_flow.py <data_dir> <out_json>
"""
import ast
import collections
import io
import json
import pathlib
import sys
import tarfile
import zipfile

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase1_challenge2020_checks import ARCHIVE, index_archive, read_lead_matrix  # noqa: E402
from phase1_code_checks import active_span, iter_part, load_table, PARTS  # noqa: E402
from phase1_signal_checks import challenge_groups, cn_index, cn_signal  # noqa: E402

SECONDS = 7
FLAT = 1e-6
AF, AFL = "164889003", "164890007"
SINUS = {"426783006", "426177001", "427084000", "427393009"}
UNITS = {"ptb-xl": "ptb-xl", "chapman_shaoxing": "chapman", "sph": "sph", "code-15": "code-15",
         "georgia": "georgia", "cpsc_2018": "cpsc", "cpsc_2018_extra": "cpsc"}


def has_flat_lead(leads_by_samples, fs):
    """Return True when any lead is constant in the central 7 s. Expects leads on the first axis."""
    need = SECONDS * fs
    start = (leads_by_samples.shape[1] - need) // 2
    return bool((leads_by_samples[:, start:start + need].std(axis=1) < FLAT).any())


def row(unit, name, cluster, samples, fs, signal, af, afl, sinus):
    return {
        "unit": unit, "name": str(name), "cluster": str(cluster), "af": bool(af), "afl": bool(afl), "sinus": bool(sinus),
        "samples": samples, "short": samples < SECONDS * fs,
        "flat": False if samples < SECONDS * fs else has_flat_lead(signal, fs),
    }


def ptbxl(data):
    with zipfile.ZipFile(data / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
        table_name = next(n for n in archive.namelist() if n.endswith("ptbxl_database.csv"))
        root = table_name.rsplit("/", 1)[0]
        table = pd.read_csv(archive.open(table_name))
        for item in table.itertuples():
            codes = set(ast.literal_eval(item.scp_codes))
            signal = np.frombuffer(archive.read(f"{root}/{item.filename_hr}.dat"), dtype=np.int16).reshape(-1, 12).T
            yield row("ptb-xl", pathlib.Path(item.filename_hr).stem, f"p{item.patient_id}", signal.shape[1], 500, signal,
                      "AFIB" in codes, "AFLT" in codes, bool(codes & {"SR", "STACH", "SBRAD", "SARRH"}))


def chapman(data):
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        index = cn_index(archive, challenge_groups(data))
        for item in index[index.group == "chapman_shaoxing"].itertuples():
            signal = cn_signal(archive, item.hea)
            yield row("chapman", item.record, item.record, signal.shape[1], 500, signal,
                      AF in item.dx, AFL in item.dx, bool(item.dx & SINUS))


def sph(data):
    meta = pd.read_csv(data / "sph" / "metadata.csv").set_index("ECG_ID")
    with tarfile.open(data / "sph" / "records.tar.gz", "r:*") as archive:
        for member in archive:
            stem = pathlib.Path(member.name).stem
            if member.name.endswith(".h5") and stem in meta.index:
                with h5py.File(io.BytesIO(archive.extractfile(member).read()), "r") as handle:
                    signal = handle["ecg"][()]
                codes = {x.split("+")[0].strip() for x in str(meta.loc[stem, "AHA_Code"]).split(";")}
                yield row("sph", stem, meta.loc[stem, "Patient_ID"], signal.shape[1], 500, signal,
                          "50" in codes, "51" in codes, bool(codes & {"21", "22", "23"}))


def code15(data):
    table = load_table(data)
    for part in PARTS:
        for exam_id, record in iter_part(data / "code-15" / "hdf5" / part):
            if exam_id not in table.index:
                continue
            start, stop = active_span(record)
            info = table.loc[exam_id]
            yield row("code-15", exam_id, f"p{info.patient_id}", stop - start, 400, record[start:stop].T,
                      info.AF, False, bool(info.SB or info.ST or info.normal_ecg))


def challenge(data):
    with zipfile.ZipFile(data / ARCHIVE) as archive:
        for item in index_archive(archive).itertuples():
            signal = read_lead_matrix(archive, item.hea)
            yield row(UNITS[item.group], item.record, item.record, signal.shape[1], 500, signal,
                      AF in item.dx, AFL in item.dx, bool(item.dx & SINUS))


def duplicate_groups(out_dir):
    """Union confirmed twelve-lead duplicates inside one analysis unit."""
    pairs = pd.read_csv(out_dir / "overlap_all_sources.csv", dtype={"record_a": str, "record_b": str})
    pairs = pairs[pairs.confirmed]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for item in pairs.itertuples():
        a, b = UNITS.get(item.source_a), UNITS.get(item.source_b)
        if a and a == b:
            parent[find((a, item.record_a))] = find((b, item.record_b))
    groups = collections.defaultdict(set)
    for key in list(parent):
        groups[find(key)].add(key)
    return list(groups.values())


def main(data, out):
    rows = []
    for reader in (ptbxl, chapman, sph, code15, challenge):
        rows.extend(reader(data))
        print(reader.__name__, len(rows), flush=True)
    table = pd.DataFrame(rows)
    table["key"] = list(zip(table.unit, table.name))
    status = dict(zip(table.key, table.af))
    discordant, grouped = set(), {}
    for number, group in enumerate(duplicate_groups(out.parent if out.parent.name == "audit" else out.parent)):
        for key in group:
            grouped[key] = number
        if len({status[k] for k in group if k in status}) > 1:
            discordant |= group

    report = {"rules": {"minimum_seconds": SECONDS, "flat_std_below": FLAT}, "units": {}}
    for unit, part in table.groupby("unit"):
        entry = {"records": len(part), "af_before": int(part.af.sum())}
        keep = pd.Series(True, index=part.index)
        for name, mask in (("short", part.short), ("flat_lead", part.flat), ("afl_without_af", part.afl & ~part.af),
                           ("af_with_sinus_statement", part.af & part.sinus),
                           ("discordant_duplicate_groups", part.key.isin(discordant))):
            removed = keep & mask
            entry["removed_" + name] = int(removed.sum())
            entry["af_removed_" + name] = int(part.af[removed].sum())
            keep &= ~mask
        kept = part[keep]
        clusters = [f"d{grouped[k]}" if k in grouped else c for k, c in zip(kept.key, kept.cluster)]
        if unit == "sph":
            ten = kept[kept.samples == 5000]
            entry["sph_exact_10s_records"], entry["sph_exact_10s_af"] = len(ten), int(ten.af.sum())
        entry.update({
            "signal_passing_records": int((~(part.short | part.flat)).sum()),
            "final_records": len(kept), "final_af": int(kept.af.sum()),
            "final_prevalence_pct": round(100 * float(kept.af.mean()), 2),
            "final_clusters": len(set(clusters)), "records_in_duplicate_groups": int(kept.key.isin(grouped).sum()),
        })
        report["units"][unit] = entry
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
