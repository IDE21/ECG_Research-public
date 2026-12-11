"""Check the built signal store and partitions against the frozen protocol. Writes counts and pass or fail only.

Exits with status 1 when any check fails.

Usage: python scripts/phase3_verify.py <audit_dir> <store_dir>
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase2_cohort_flow import UNITS, duplicate_groups  # noqa: E402
from phase3_signal import WINDOW  # noqa: E402
from phase3_splits import (  # noqa: E402
    EXTERNAL, FOLDS, PARTITIONS, PRIMARY, assign_partitions, find_leakage, fold_masks, merge_clusters, partition_hash,
)

EXPECTED = {  # A_s, B_s, AF in B_s, from the frozen protocol table
    "ptb-xl": (21798, 21742, 1514), "chapman": (10232, 9794, 1780), "sph": (25770, 25669, 673),
    "code-15": (39329, 39299, 779), "georgia": (10283, 10081, 534), "cpsc": (10301, 10204, 1346),
}
SPH_TEN_SECONDS = (18819, 224)
FRACTION_TOLERANCE = 0.015
RESIDUAL_LIMIT = 0.10
BLOCK = 2000


def check_signals(manifest, store):
    report = {}
    for unit, part in manifest[manifest.in_a].groupby("unit"):
        path = store / f"{unit}.f32"
        count = len(part)
        size_ok = path.stat().st_size == count * 12 * WINDOW * 4
        data = np.memmap(path, dtype=np.float32, mode="r", shape=(count, 12, WINDOW))
        finite, sd_off, zero_leads = True, 0, 0
        for start in range(0, count, BLOCK):
            block = np.asarray(data[start:start + BLOCK])
            finite &= bool(np.isfinite(block).all())
            sd_off += int((np.abs(block.std(axis=(1, 2)) - 1) > 1e-3).sum())
            zero_leads += int((block.std(axis=2) == 0).any(axis=1).sum())
        report[unit] = {
            "records": count, "file_size_ok": bool(size_ok), "all_finite": finite, "records_sd_not_one": sd_off,
            "records_with_zero_lead": zero_leads, "index_contiguous": bool((np.sort(part["index"].values) == np.arange(count)).all()),
            "median_sd_mv": round(float(part.sd_mv.median()), 4), "p99_max_abs": round(float(part.max_abs.quantile(0.99)), 1),
            "median_einthoven_residual": round(float(part.einthoven.median()), 4),
            "median_goldberger_residual": round(float(part.goldberger.median()), 4),
        }
    return report


def main(audit, store):
    manifest = pd.read_csv(store / "manifest.csv.gz", dtype={"record": str, "patient": str, "partition": str, "cluster": str},
                           keep_default_na=False, na_values={"age": [""], "sd_mv": [""], "max_abs": [""], "einthoven": [""], "goldberger": [""]})
    groups = duplicate_groups(audit)
    checks = {}

    counts = {}
    for unit, (a_count, b_count, af_count) in EXPECTED.items():
        part = manifest[manifest.unit == unit]
        found = (int(part.in_a.sum()), int(part.in_b.sum()), int((part.in_b & part.af).sum()))
        counts[unit] = {"expected": [a_count, b_count, af_count], "found": list(found)}
        checks[f"counts_{unit}"] = found == (a_count, b_count, af_count)
    sph = manifest[(manifest.unit == "sph") & manifest.in_b & (manifest.samples == 5000)]
    checks["counts_sph_10s"] = (len(sph), int(sph.af.sum())) == SPH_TEN_SECONDS

    problems = find_leakage(manifest, groups)
    checks["leakage_none"] = not problems

    rebuilt = manifest.copy()
    rebuilt["cluster"] = merge_clusters(rebuilt, groups)
    rebuilt["partition"] = assign_partitions(rebuilt)
    digest = partition_hash(manifest)
    checks["partition_reproducible"] = partition_hash(rebuilt) == digest

    pairs = pd.read_csv(audit / "overlap_all_sources.csv", dtype={"record_a": str, "record_b": str})
    pairs = pairs[pairs.confirmed]
    across = [UNITS.get(a) != UNITS.get(b) and UNITS.get(a) and UNITS.get(b) for a, b in zip(pairs.source_a, pairs.source_b)]
    checks["no_confirmed_duplicates_across_sources"] = not any(across)

    shares = {}
    used = manifest[manifest.in_a & manifest.unit.isin(PRIMARY)]
    for unit, part in used.groupby("unit"):
        table = part.partition.value_counts(normalize=True)
        final = part[part.in_b]
        shares[unit] = {
            name: {"record_share": round(float(table[name]), 4),
                   "af_pct": round(100 * float(final[final.partition == name].af.mean()), 2),
                   "records": int((part.partition == name).sum())} for name in PARTITIONS}
        target = {"train": 0.70}
        checks[f"fractions_{unit}"] = all(abs(table[name] - target.get(name, 0.10)) <= FRACTION_TOLERANCE for name in PARTITIONS)

    folds = {}
    for fold in FOLDS:
        masks = fold_masks(manifest, fold)
        folds[fold] = {name: int(mask.sum()) for name, mask in masks.items()}
        folds[fold]["train_af"] = int((masks["train"] & manifest.af).sum())

    signals = check_signals(manifest, store)
    for unit, entry in signals.items():
        checks[f"signals_{unit}"] = (entry["file_size_ok"] and entry["all_finite"] and entry["index_contiguous"]
                                     and entry["records_sd_not_one"] == 0 and entry["records_with_zero_lead"] == 0)
        checks[f"lead_order_{unit}"] = (entry["median_einthoven_residual"] < RESIDUAL_LIMIT
                                        and entry["median_goldberger_residual"] < RESIDUAL_LIMIT)
    checks["no_nonfinite_input"] = not manifest.nonfinite.any()
    checks["all_records_twelve_leads"] = bool((manifest.leads == 12).all())

    report = {
        "all_passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}, "leakage_problems": problems,
        "counts_vs_protocol": counts, "partition_sha256": digest, "partition_shares": shares, "fold_sizes": folds, "signals": signals,
        "clusters": {u: int(p.cluster.nunique()) for u, p in manifest[manifest.in_a].groupby("unit")},
        "external_sources": list(EXTERNAL),
    }
    (audit / "phase3_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
