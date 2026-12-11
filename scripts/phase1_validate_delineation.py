"""Compare NeuroKit2 interval estimates with the 12SL, Uni-G and ECGDeli features of PTB-XL+. No model is trained.

Usage: python scripts/phase1_validate_delineation.py <data_dir> <out_json>
"""
import json
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase1_signal_checks import delineate  # noqa: E402

DATA = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
rng = np.random.default_rng(43)
COLUMNS = {"QRS": "QRS_Dur_Global", "QT": "QT_Int_Global", "PR": "PR_Int_Global", "RR": "RR_Mean_Global"}
REFERENCES = {"12sl": "12sl_features.csv", "unig": "unig_features.csv", "ecgdeli": "ecgdeli_features.csv"}

tables = {}
with zipfile.ZipFile(DATA / "ptb-xl-plus" / "ptb-xl-plus-1.0.1.zip") as archive:
    for key, suffix in REFERENCES.items():
        name = next(n for n in archive.namelist() if n.endswith("/features/" + suffix))
        tables[key] = pd.read_csv(archive.open(name), index_col="ecg_id")[list(COLUMNS.values())]

rows = []
with zipfile.ZipFile(DATA / "ptb-xl" / "ptb-xl-1.0.3.zip") as archive:
    names = archive.namelist()
    table = next(n for n in names if n.endswith("ptbxl_database.csv"))
    meta = pd.read_csv(archive.open(table), index_col="ecg_id")
    root = table.rsplit("/", 1)[0]
    chosen = meta.loc[meta.index.intersection(tables["ecgdeli"].index)]
    for ecg_id, row in chosen.iloc[rng.choice(len(chosen), 300, replace=False)].iterrows():
        raw = archive.read(f"{root}/{row.filename_hr}.dat")
        lead = np.frombuffer(raw, dtype=np.int16).reshape(-1, 12)[:, 1].astype(np.float32) / 1000.0
        try:
            values = delineate(lead, 500)
        except Exception:
            values = {"HR": np.nan, "QRS": np.nan, "QT": np.nan, "PR": np.nan}
        rows.append({"ecg_id": ecg_id, **values})
ours = pd.DataFrame(rows).set_index("ecg_id")

report = {"n": len(ours), "neurokit_median": {k: round(float(ours[k].median()), 1) for k in ("QRS", "QT", "PR")}}
for reference, features in tables.items():
    df = ours.join(features)
    entry = {}
    for key in ("QRS", "QT", "PR"):
        pair = df[[key, COLUMNS[key]]].dropna()
        diff = pair[key] - pair[COLUMNS[key]]
        entry[key] = {
            "pairs": len(pair), "reference_median": round(float(pair[COLUMNS[key]].median()), 1),
            "median_difference": round(float(diff.median()), 1), "abs_diff_p90": round(float(diff.abs().quantile(0.9)), 1),
            "spearman": round(float(pair[key].corr(pair[COLUMNS[key]], method="spearman")), 3),
        }
    pair = df[["HR", COLUMNS["RR"]]].dropna()
    entry["HR_spearman_vs_rr_inverse"] = round(float(pair.HR.corr(-pair[COLUMNS["RR"]], method="spearman")), 3)
    report[reference] = entry
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=1))
