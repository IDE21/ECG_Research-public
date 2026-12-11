# Re-estimating the abstention cut from unlabeled ECGs

Code, tests and aggregate results for the preregistered study *Re-Estimating the Abstention Cut from Unlabeled ECGs Preserves Missed-AF Rates but Not Always Specificity Across Unseen Sources*.

The study asks whether a selective atrial fibrillation (AF) classifier for the 12-lead ECG keeps its referral rate, missed-AF rate and specificity on a new data source when only the abstention cut is re-estimated from unlabeled recordings of that source.

## Preregistration

| Registration | Link | Deposited |
|---|---|---|
| Protocol | https://osf.io/qm6w2 | 9 November 2026, before any model was trained |
| Addendum 1 (preprocessing, network, training) | https://osf.io/txznj | 10 November 2026, before training |
| Addendum 2 (evaluation implementation) | https://osf.io/brh42 | 12 November 2026, before any analysis of held-out sources |

The registrations are embargoed. Each one carries SHA-256 fingerprints of the deposited files.

## Contents

| Path | What it holds |
|---|---|
| `PROTOCOL.md`, `ADDENDUM.md`, `ADDENDUM2.md` | Protocol and addenda |
| `PIPELINE.md`, `EVALUATION.md` | Implementation details of preprocessing and evaluation |
| `DATA_CATALOG.md`, `ETHICS_SOURCES.md`, `CLAIMS.md`, `PREREGISTRATION.md` | Data audit, source ethics, claims table, registration log |
| `scripts/` | All analysis code, one script per step (`phase1_*` to `phase7_*`) |
| `tests/` | Unit tests for preprocessing, training outputs and evaluation |
| `audit/` | Aggregate outputs of every step (JSON), including the registered results (`phase5_results.json`) and post hoc analyses (`phase7_posthoc.json`) |

Some working documents are written in Arabic. The registered versions are on OSF.

## Not included

- ECG recordings. Obtain each source from its provider under its license: PTB-XL, Chapman-Shaoxing and the PhysioNet/CinC Challenge 2020 sources (CC BY 4.0), SPH (CC0) and CODE-15% (CC BY 4.0).
- Trained weights, per-record predictions and record-level tables, because record-level outputs can be linked to identifiers in public metadata.
- Record identifiers. Where two audit files listed example records, the examples are replaced by counts.

## Steps

| Step | Scripts |
|---|---|
| 1. Data audit | `phase1_*.py` |
| 2. Cohort flow and margin simulation | `phase2_cohort_flow.py`, `phase2_sesoi_simulation.py` |
| 3. Preprocessing and frozen partitions | `phase3_preprocess.py`, `phase3_splits.py`, `phase3_verify.py` |
| 4. Training (ResNet and CNN-BiGRU, 5 seeds) | `phase4_train.py`, `phase4_verify_outputs.py` |
| 5. Registered evaluation | `phase5_evaluate.py`, `phase5_actual_rates.py`, `phase5_supplement.py` |
| 6. Tables and figures | `phase6_tables.py`, `phase6_figures.py` |
| 7. Post hoc analyses | `phase7_posthoc.py` |

## Environment

Python 3.11. Pinned packages are in `requirements.txt`.

```bash
pip install -r requirements.txt
python -m pytest tests
```

Training used PyTorch on Apple MPS. Exact numerical reproducibility on MPS is not guaranteed.
