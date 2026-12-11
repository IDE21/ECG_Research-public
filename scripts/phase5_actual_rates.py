"""Actual sensitivity and specificity at each policy's decision threshold (EVALUATION.md, item 25).

Registered in the protocol but missed by phase5_evaluate.py; computed after the primary run. Changes no estimate.

Usage: python scripts/phase5_actual_rates.py <store_dir> <work_dir> <out_json>
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase4_train import ARM_FOLDS  # noqa: E402
from phase5_evaluate import (  # noqa: E402
    PRIMARY_M, SINGLE, decision_threshold, jsonable, load_fold, load_manifest, make_draws, M_VALUES, DRAWS,
)


def rates_at(z, af, t):
    return 100 * float(np.mean(z[af] > t)), 100 * float(np.mean(z[~af] <= t))


def one_model(z, target, reference_z, reference, draws):
    b = target.in_b
    t_frozen = decision_threshold(reference_z, reference.af, reference.units)
    t_ref = decision_threshold(z[b], target.af[b])
    out = {"frozen": rates_at(z[b], target.af[b], t_frozen), "reference": rates_at(z[b], target.af[b], t_ref)}
    labelled = []
    for drawn in draws:
        inside = drawn[b[drawn]]
        t = decision_threshold(z[inside], target.af[inside])
        keep = np.ones(len(z), bool)
        keep[drawn] = False
        rest = keep & b
        labelled.append(rates_at(z[rest], target.af[rest], t))
    labelled = np.array(labelled)
    out["labelled_median"] = (float(np.median(labelled[:, 0])), float(np.median(labelled[:, 1])))
    out["labelled_p5_p95_specificity"] = (float(np.percentile(labelled[:, 1], 5)), float(np.percentile(labelled[:, 1], 95)))
    out["threshold_partition_specificity_by_source"] = {
        u: 100 * float(np.mean(reference_z[(reference.units == u) & ~reference.af] <= t_frozen)) for u in np.unique(reference.units)}
    return out


def main(store, work, out_path):
    manifest = load_manifest(store)
    report = {"note": "Sensitivity and specificity in percent on B_s of the held-out source; frozen threshold is also the unlabeled policy's threshold.",
              "results": {}}
    for arch, folds in ARM_FOLDS.items():
        for fold in folds:
            reference, targets, _, _ = load_fold(manifest, work, arch, fold)
            for unit, target in targets.items():
                draws = make_draws(target.clusters, target.unit, M_VALUES, DRAWS)[PRIMARY_M]
                per = {name: one_model(target.z[name], target, reference.z[name], reference, draws) for name in SINGLE + ["ensemble"]}
                single = {}
                for key in ("frozen", "reference", "labelled_median", "labelled_p5_p95_specificity"):
                    single[key] = [float(np.mean([per[n][key][i] for n in SINGLE])) for i in range(2)]
                single["threshold_partition_specificity_by_source"] = {
                    u: float(np.mean([per[n]["threshold_partition_specificity_by_source"][u] for n in SINGLE]))
                    for u in per[SINGLE[0]]["threshold_partition_specificity_by_source"]}
                report["results"].setdefault(arch, {})[unit] = {"single": single, "ensemble": per["ensemble"]}
                print(arch, unit, "done", flush=True)
    pathlib.Path(out_path).write_text(json.dumps(jsonable(report), indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3])
