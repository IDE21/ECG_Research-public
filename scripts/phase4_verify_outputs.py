"""Check that every registered model exists and that its saved logits match its fold. Computes no held-out metric.

Writes counts, epochs and pass or fail only. Exits with status 1 when any check fails.

Usage: python scripts/phase4_verify_outputs.py <store_dir> <work_dir> <audit_dir>
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase3_splits import ALL_PRIMARY, EXTERNAL, fold_masks  # noqa: E402
from phase4_train import ARM_FOLDS, MAX_EPOCHS, SAVED_PARTITIONS, SEEDS, STOP_PATIENCE  # noqa: E402


def main(store, work, audit):
    manifest = pd.read_csv(store / "manifest.csv.gz", dtype={"record": str, "patient": str, "partition": str, "cluster": str},
                           keep_default_na=False, na_values={"age": [""], "sd_mv": [""], "max_abs": [""], "einthoven": [""], "goldberger": [""]})
    checks, models = {}, {}
    for arch, folds in ARM_FOLDS.items():
        for fold in folds:
            masks = fold_masks(manifest, fold)
            held = set(EXTERNAL) if fold == ALL_PRIMARY else {fold}
            for seed in SEEDS:
                tag = f"{arch}/{fold}/seed{seed}"
                npz, pt = work / "predictions" / arch / fold / f"seed{seed}.npz", work / "models" / arch / fold / f"seed{seed}.pt"
                info = work / "models" / arch / fold / f"seed{seed}.json"
                ok = npz.exists() and pt.exists() and info.exists()
                problems = [] if ok else ["missing file"]
                if ok:
                    saved, meta = np.load(npz), json.loads(info.read_text())
                    for name in SAVED_PARTITIONS:
                        expected = manifest[masks[name]]
                        if not np.array_equal(saved[f"{name}_record"], expected.record.to_numpy(dtype=str)):
                            problems.append(f"{name} records differ from fold")
                        if not np.array_equal(saved[f"{name}_unit"], expected.unit.to_numpy(dtype=str)):
                            problems.append(f"{name} units differ from fold")
                        if not np.isfinite(saved[f"{name}_logit"]).all():
                            problems.append(f"{name} has non-finite logits")
                        units = set(saved[f"{name}_unit"])
                        if name == "target_a" and units != held:
                            problems.append("target holds other sources")
                        if name != "target_a" and units & held:
                            problems.append(f"held-out source in {name}")
                    history = meta["history"]
                    losses = [row["early_stop_loss"] for row in history]
                    if meta["best_epoch"] != int(np.argmin(losses)):
                        problems.append("best epoch is not the lowest validation loss")
                    stopped_early = len(history) - 1 - meta["best_epoch"] >= STOP_PATIENCE
                    if not (stopped_early or len(history) == MAX_EPOCHS):
                        problems.append("ended without early stopping or the epoch limit")
                    models[tag] = {"epochs": len(history), "best_epoch": meta["best_epoch"], "best_validation_loss": round(min(losses), 5),
                                   "minutes": round(sum(row["seconds"] for row in history) / 60, 1), "device": meta["device"]}
                checks[tag] = problems
    report = {
        "all_passed": not any(checks.values()), "models_expected": len(checks),
        "models_complete": sum(not p for p in checks.values()), "problems": {k: v for k, v in checks.items() if v},
        "held_out_metrics_computed": False, "models": models,
        "total_training_hours": round(sum(m["minutes"] for m in models.values()) / 60, 1),
    }
    (audit / "phase4_training_outputs.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=1))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
