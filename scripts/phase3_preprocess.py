"""Build the unified signal store, the record manifest and the frozen partitions. No model is trained.

Output in <out_dir>, which stays out of the repository because the manifest holds record and patient identifiers:
  <unit>.f32        float32 array of records x 12 leads x 2800 samples, A_s records only
  manifest.csv.gz   one row per record, with cohort flags, cluster, partition and index into the array

Usage: python scripts/phase3_preprocess.py <data_dir> <audit_dir> <out_dir>
"""
import ast
import io
import pathlib
import re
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
from phase2_cohort_flow import AF, AFL, SINUS, UNITS, duplicate_groups  # noqa: E402
from phase3_signal import has_flat_lead, is_short, limb_lead_residuals, transform  # noqa: E402
from phase3_splits import assign_partitions, merge_clusters  # noqa: E402

GAIN_PER_MV = 1000.0
PTBXL_MASKED_AGE = 300


def meta(unit, record, patient, af, afl, sinus, age, sex, date="", site="", device=""):
    return {"unit": unit, "record": str(record), "patient": str(patient), "af": bool(af), "afl": bool(afl), "sinus": bool(sinus),
            "age": float(age) if age is not None and np.isfinite(age) else np.nan, "sex": sex, "date": date, "site": site, "device": device}


def header_field(text, key):
    found = re.search(rf"#\s*{key}:\s*(.*)", text)
    return found.group(1).strip() if found else ""


def to_age(value):
    try:
        age = float(value)
    except ValueError:
        return np.nan
    return age if age >= 0 else np.nan


def to_sex(value):
    return {"male": "M", "m": "M", "female": "F", "f": "F"}.get(str(value).strip().lower(), "")


def ptbxl(data):
    with zipfile.ZipFile(data / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
        table_name = next(n for n in archive.namelist() if n.endswith("ptbxl_database.csv"))
        root = table_name.rsplit("/", 1)[0]
        table = pd.read_csv(archive.open(table_name))
        for item in table.itertuples():
            codes = set(ast.literal_eval(item.scp_codes))
            signal = np.frombuffer(archive.read(f"{root}/{item.filename_hr}.dat"), dtype=np.int16).reshape(-1, 12).T / GAIN_PER_MV
            age = np.nan if item.age >= PTBXL_MASKED_AGE else item.age
            yield meta("ptb-xl", pathlib.Path(item.filename_hr).stem, f"p{item.patient_id}", "AFIB" in codes, "AFLT" in codes,
                       bool(codes & {"SR", "STACH", "SBRAD", "SARRH"}), age, {0: "M", 1: "F"}.get(item.sex, ""),
                       str(item.recording_date), str(item.site), str(item.device)), signal, 500


def chapman(data):
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        index = cn_index(archive, challenge_groups(data))
        for item in index[index.group == "chapman_shaoxing"].itertuples():
            text = archive.read(item.hea).decode("utf-8", "replace")
            signal = np.asarray(cn_signal(archive, item.hea), dtype=np.float64) / GAIN_PER_MV
            yield meta("chapman", item.record, item.record, AF in item.dx, AFL in item.dx, bool(item.dx & SINUS),
                       to_age(header_field(text, "Age")), to_sex(header_field(text, "Sex"))), signal, 500


def sph(data):
    table = pd.read_csv(data / "sph" / "metadata.csv").set_index("ECG_ID")
    with tarfile.open(data / "sph" / "records.tar.gz", "r:*") as archive:
        for member in archive:
            stem = pathlib.Path(member.name).stem
            if member.name.endswith(".h5") and stem in table.index:
                with h5py.File(io.BytesIO(archive.extractfile(member).read()), "r") as handle:
                    signal = handle["ecg"][()].astype(np.float64)
                info = table.loc[stem]
                codes = {x.split("+")[0].strip() for x in str(info.AHA_Code).split(";")}
                yield meta("sph", stem, info.Patient_ID, "50" in codes, "51" in codes, bool(codes & {"21", "22", "23"}),
                           to_age(info.Age), to_sex(info.Sex), str(info.Date)), signal, 500


def code15(data):
    table = load_table(data)
    for part in PARTS:
        for exam_id, record in iter_part(data / "code-15" / "hdf5" / part):
            if exam_id not in table.index:
                continue
            start, stop = active_span(record)
            info = table.loc[exam_id]
            yield meta("code-15", exam_id, f"p{info.patient_id}", info.AF, False, bool(info.SB or info.ST or info.normal_ecg),
                       info.age, "M" if info.is_male else "F"), np.asarray(record[start:stop].T, dtype=np.float64), 400


def challenge(data):
    with zipfile.ZipFile(data / ARCHIVE) as archive:
        for item in index_archive(archive).itertuples():
            signal = np.asarray(read_lead_matrix(archive, item.hea), dtype=np.float64) / GAIN_PER_MV
            yield meta(UNITS[item.group], item.record, item.record, AF in item.dx, AFL in item.dx, bool(item.dx & SINUS),
                       item.age, to_sex(item.sex)), signal, 500


READERS = (ptbxl, chapman, sph, code15, challenge)


def main(data, audit, out):
    out.mkdir(parents=True, exist_ok=True)
    stores, counts, rows = {}, {}, []
    for reader in READERS:
        for info, signal, fs in reader(data):
            samples = signal.shape[1]
            short = is_short(samples, fs)
            finite = bool(np.isfinite(signal).all())
            flat = False if short or not finite else has_flat_lead(signal, fs)
            info.update(fs=fs, samples=samples, short=short, flat=flat, nonfinite=not finite, leads=signal.shape[0], index=-1,
                        sd_mv=np.nan, max_abs=np.nan, einthoven=np.nan, goldberger=np.nan)
            if not (short or flat or not finite):
                unit = info["unit"]
                if unit not in stores:
                    stores[unit], counts[unit] = open(out / f"{unit}.f32", "wb"), 0
                window, scale = transform(signal, fs)
                stores[unit].write(window.tobytes())
                info["einthoven"], info["goldberger"] = limb_lead_residuals(signal, fs)
                info.update(index=counts[unit], sd_mv=scale, max_abs=float(np.abs(window).max()))
                counts[unit] += 1
            rows.append(info)
        print(reader.__name__, len(rows), flush=True)
    for handle in stores.values():
        handle.close()

    manifest = pd.DataFrame(rows)
    manifest["in_a"] = manifest["index"] >= 0
    keys = list(zip(manifest.unit, manifest.record))
    status, groups, discordant = dict(zip(keys, manifest.af)), duplicate_groups(audit), set()
    for group in groups:
        if len({status[k] for k in group if k in status}) > 1:
            discordant |= group
    manifest["discordant"] = [k in discordant for k in keys]
    manifest["in_b"] = manifest.in_a & ~(manifest.afl & ~manifest.af) & ~(manifest.af & manifest.sinus) & ~manifest.discordant
    manifest["cluster"] = merge_clusters(manifest, groups)
    manifest["partition"] = assign_partitions(manifest)
    manifest.to_csv(out / "manifest.csv.gz", index=False)
    print(manifest.groupby("unit")[["in_a", "in_b"]].sum(), flush=True)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
