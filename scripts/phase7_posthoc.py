"""Post hoc analyses, not registered, chosen after the primary results (manuscript Section 2.13).

A. Abstention gap by age (<65 / >=65) on the internal test partitions of the training sources, frozen policy.
   Question: is the larger gap at >=65 seen on held-out sources also present without a source shift?
B. Chapman-Shaoxing negatives on B_s by the source's rhythm and condition codes: share above the frozen threshold t.
   Question: which labelled conditions make up the negatives that the frozen threshold calls AF?

Only aggregate counts are written; no record identifiers.
Usage: python -I scripts/phase7_posthoc.py <store_dir> <work_dir> <data_dir> <out_json>
"""
import io
import json
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase3_splits import fold_masks  # noqa: E402
from phase4_train import ARM_FOLDS  # noqa: E402
from phase5_evaluate import (  # noqa: E402
    AGE_CUT, REFERRAL, SINGLE, decision_threshold, load_fold, load_manifest, weighted_quantile,
)

ROOT = "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/"
MIN_NEGATIVES = 30


def frozen_policy(reference, name):
    t = decision_threshold(reference.z[name], reference.af, reference.units)
    return t, weighted_quantile(np.abs(reference.z[name] - t), REFERRAL)


def internal_age_gap(manifest, work, arch, fold):
    reference, _, internal, _ = load_fold(manifest, work, arch, fold)
    rows = manifest[fold_masks(manifest, fold)["internal_test"]].reset_index(drop=True)
    saved = np.load(work / "predictions" / arch / fold / "seed1.npz")
    if not np.array_equal(rows.record.to_numpy(str), saved["internal_test_record"]):
        raise ValueError(f"{arch}/{fold}: internal test records do not match")
    age = rows.age.to_numpy(float)
    groups = {"all": np.ones(len(rows), bool), f"age_lt_{AGE_CUT}": age < AGE_CUT, f"age_ge_{AGE_CUT}": age >= AGE_CUT}
    out = {}
    for unit in sorted(pd.unique(rows.unit)):
        in_unit = (rows.unit == unit).to_numpy()
        for label, g in groups.items():
            sel = in_unit & g
            if sel.sum() == 0:
                continue
            gaps = []
            for name in SINGLE:
                t, tau = frozen_policy(reference, name)
                gaps.append(100 * (np.mean(np.abs(internal[name][sel] - t) < tau) - REFERRAL))
            out.setdefault(unit, {})[label] = {"G_single_mean": float(np.mean(gaps)), "records": int(sel.sum()), "af": int(rows.af.to_numpy(bool)[sel].sum())}
    return out


def chapman_codes(data):
    with zipfile.ZipFile(data / "ecg-arrhythmia" / "ecg-arrhythmia-1.0.0.zip") as archive:
        names = pd.read_csv(io.BytesIO(archive.read(ROOT + "ConditionNames_SNOMED-CT.csv")), encoding="utf-8-sig")
        acronym = dict(zip(names["Snomed_CT"].astype(str), names["Acronym Name"]))
        codes = {}
        for item in archive.namelist():
            if item.endswith(".hea") and "/WFDBRecords/" in item:
                for line in archive.read(item).decode("latin-1").splitlines():
                    if line.startswith("#Dx:"):
                        codes[pathlib.PurePosixPath(item).stem] = [c.strip() for c in line[4:].split(",") if c.strip()]
    return codes, acronym


def chapman_negatives(manifest, work, data):
    codes, acronym = chapman_codes(data)
    out = {}
    for arch in ("resnet", "cnn_bigru"):
        reference, targets, _, _ = load_fold(manifest, work, arch, "chapman")
        target = targets["chapman"]
        neg = target.in_b & ~target.af
        records = target.rows.record.to_numpy(str)[neg]
        missing = int(sum(r not in codes for r in records))
        above = {}
        for name in SINGLE + ["ensemble"]:
            t, _ = frozen_policy(reference, name)
            above[name] = target.z[name][neg] > t
        mean_above = np.mean([above[n] for n in SINGLE], axis=0)
        per_code = {}
        for i, r in enumerate(records):
            for c in set(codes.get(r, [])):
                per_code.setdefault(acronym.get(c, c), []).append(i)
        rows = {}
        for label, idx in per_code.items():
            if len(idx) < MIN_NEGATIVES:
                continue
            idx = np.array(idx)
            rows[label] = {"negatives": int(len(idx)),
                           "pct_above_t_single_mean": 100 * float(mean_above[idx].mean()),
                           "pct_above_t_ensemble": 100 * float(above["ensemble"][idx].mean()),
                           "share_of_all_negatives_above_t_single_mean_pct": 100 * float(mean_above[idx].sum() / mean_above.sum())}
        out[arch] = {"negatives": int(neg.sum()), "headers_missing": missing,
                     "pct_above_t_single_mean": 100 * float(mean_above.mean()), "pct_above_t_ensemble": 100 * float(above["ensemble"].mean()),
                     "by_code": dict(sorted(rows.items(), key=lambda kv: -kv[1]["share_of_all_negatives_above_t_single_mean_pct"]))}
    return out


def main(store, work, data, out_path):
    manifest = load_manifest(store)
    report = {"note": "Post hoc, not registered; descriptive point estimates without intervals. Codes can co-occur, so shares by code do not sum to 100.",
              "internal_age_gap": {arch: {fold: internal_age_gap(manifest, work, arch, fold) for fold in folds} for arch, folds in ARM_FOLDS.items()},
              "chapman_negatives_by_code": chapman_negatives(manifest, work, data)}
    pathlib.Path(out_path).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4])
