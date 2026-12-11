"""Share of draws at m = 500 with no accepted AF, which EVALUATION.md item 9 excludes from the mean of R_s and requires to be reported.

Omitted by phase5_evaluate.py; computed after the primary run from the same saved predictions and draws. Changes no estimate.
Usage: python -I scripts/phase5_excluded_draws.py <store_dir> <work_dir> <out_json>
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase4_train import ARM_FOLDS  # noqa: E402
from phase5_evaluate import DRAWS, M_VALUES, PRIMARY_M, SINGLE, assess, load_fold, load_manifest, make_draws  # noqa: E402


def main(store, work, out_path):
    manifest = load_manifest(store)
    report = {"note": "Percentage of the 1000 draws at m = 500 in which R_s was undefined (no accepted AF under unlabeled repair or the reference), "
                      "per model; seed mean and maximum over seeds, and the ensemble.", "results": {}}
    for arch, folds in ARM_FOLDS.items():
        for fold in folds:
            reference, targets, _, _ = load_fold(manifest, work, arch, fold)
            for unit, target in targets.items():
                draws = {PRIMARY_M: make_draws(target.clusters, target.unit, M_VALUES, DRAWS)[PRIMARY_M]}
                pct = {}
                for name in SINGLE + ["ensemble"]:
                    table = assess(target.z[name], target, reference.z[name], reference, draws, labelled=False)["draws"][PRIMARY_M]
                    pct[name] = 100 * float(np.mean(np.isnan(table[:, 1]) | np.isnan(table[:, 4])))
                report["results"].setdefault(arch, {})[unit] = {"single_mean_pct": float(np.mean([pct[n] for n in SINGLE])),
                                                                "single_max_pct": float(max(pct[n] for n in SINGLE)), "ensemble_pct": pct["ensemble"]}
                print(arch, unit, report["results"][arch][unit], flush=True)
    pathlib.Path(out_path).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3])
