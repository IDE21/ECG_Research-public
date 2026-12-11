# Re-Estimating the Abstention Cut from Unlabeled ECGs Preserves Missed-AF Rates but Not Always Specificity Across Unseen Sources: A Preregistered Study

Code, tests and aggregate results for the manuscript submitted to the *Journal of Biomedical Informatics*.

## Summary

Selective classifiers refer their least confident recordings to a human reader. An abstention cut set on development data shifts this referral rate on a new source. We asked whether re-estimating the cut from unlabeled local recordings is enough to keep missed atrial fibrillation (AF) and specificity among accepted recordings at the level of a policy with full local labels.

Four public 12-lead ECG sources (PTB-XL, Chapman-Shaoxing, SPH, CODE-15%; 96,504 recordings) were held out in rotation, with Georgia and CPSC 2018 as external sources. A 1D ResNet and a CNN-BiGRU were each trained with five seeds. Frozen policies missed the 20% referral target by up to 8.6 points. Re-estimating the cut from 500 unlabeled recordings kept missed AF at the full-label level in every source, but in Chapman-Shaoxing specificity among accepted recordings fell by 8.1 points, which only the prespecified specificity check detected. Labeled repair with 250 to 500 recordings closed the gap.

## Preregistration (OSF)

| Registration | Public URL (embargoed until 9 November 2028) | View-only link for editors and reviewers | Deposited |
|---|---|---|---|
| Protocol | https://osf.io/qm6w2 | https://osf.io/qm6w2/overview?view_only=cf5a35ea965a4b1ca317ad2eb9b75bb5 | 9 November 2026, before any model was trained |
| Addendum 1 (preprocessing, network, training) | https://osf.io/txznj | https://osf.io/txznj/overview?view_only=406087a243d34ac58c4512082398b08f | 10 November 2026, before training |
| Addendum 2 (evaluation implementation) | https://osf.io/brh42 | https://osf.io/brh42/overview?view_only=52b497a6ea7c4fe287315b9895d0e96c | 12 November 2026, before any analysis of held-out sources |

Each registration carries SHA-256 fingerprints of the deposited files.

## Repository structure

| Path | Contents |
|---|---|
| `scripts/` | All analysis code, one script per step (`phase1_*` to `phase7_*`) |
| `tests/` | Unit tests for preprocessing and partitions, training outputs and evaluation |
| `audit/` | Aggregate outputs of every step (JSON). The registered results are `phase5_results.json`; post hoc analyses are `phase7_posthoc.json` |
| `PROTOCOL.md`, `ADDENDUM.md`, `ADDENDUM2.md` | Protocol and addenda as registered |
| `PIPELINE.md`, `EVALUATION.md` | Implementation details of preprocessing and evaluation |
| `DATA_CATALOG.md`, `ETHICS_SOURCES.md`, `CLAIMS.md`, `PREREGISTRATION.md` | Data audit, ethics of each source, claims table, registration log |
| `requirements.txt` | Exact package versions |
| `LICENSE` | MIT license for the code |

Some working documents are written in Arabic. The registered versions are on OSF.

## Scripts and what they produce

| Script | Role | Output | Used in the manuscript |
|---|---|---|---|
| `phase1_audit.py` | Inventory of each downloaded source | `audit/phase1_inventory.json` | Section 3.2 |
| `phase1_chapman_ningbo.py` | Separates Chapman-Shaoxing from Ningbo with the Challenge 2021 file lists | `audit/chapman_ningbo.json` | Section 3.2 |
| `phase1_challenge2020_checks.py` | Georgia and CPSC checks; duplicate screen across all sources | `audit/challenge2020_audit.json`, `audit/overlap_all_sources_summary.json`, `overlap_all_sources.csv` (local only) | Section 3.2 |
| `phase1_challenge_label_versions.py` | Compares Challenge 2020 and 2021 headers | `audit/challenge_label_versions.json` | Table S1 |
| `phase1_code_checks.py` | CODE-15% inventory, RR irregularity, duplicate screen | `audit/code15_*.json`, `audit/overlap_summary_with_code.json` | Section 3.2 |
| `phase1_adjudicate_overlap.py` | Twelve-lead decision on duplicate matches involving CODE-15% | `audit/overlap_adjudication_summary.json` | Section 3.2 |
| `phase1_signal_checks.py`, `phase1_validate_delineation.py` | RR irregularity, duplicate screen, feasibility of beat detection | `audit/rr_irregularity.json`, `audit/overlap_summary.json`, `audit/pilot_delineation.json`, `audit/delineation_validation.json` | Section 3.10 |
| `phase2_cohort_flow.py` | Applies the registered cohort rules | `audit/phase2_cohort_flow.json` | Table 1 |
| `phase2_sesoi_simulation.py` | Binormal simulation of the expected noise, run before registration | `audit/phase2_sesoi_simulation.json` | Section 3.8 |
| `phase3_preprocess.py`, `phase3_signal.py` | Preprocessing of the six sources into one signal store | `data/processed/` (local only) | Section 3.3 |
| `phase3_splits.py` | Patient-level partitions and leave-one-source-out folds (deterministic) | used by `phase3_preprocess.py` | Section 3.3 |
| `phase3_verify.py` | Leakage checks and partition fingerprint | `audit/phase3_verification.json` | Table 1, Section 3.3 |
| `phase4_models.py` | 1D ResNet and CNN-BiGRU | imported by training | Section 3.4 |
| `phase4_train.py` | Training of 45 models (5 seeds per architecture and fold) | `models/`, `predictions/` (local only) | Section 3.4 |
| `phase4_verify_outputs.py` | Checks that every registered model and its logits exist | `audit/phase4_training_outputs.json` | Section 4.1 |
| `phase5_evaluate.py` | Selective classification; frozen, unlabeled and labeled repair (m = 250, 500, 1000, 2000); full-label reference; metrics; bootstrap and seed intervals | `audit/phase5_results.json` | Tables 2 and 4, Tables S3, S5 to S8 and S12, Figures 1 to 3 |
| `phase5_actual_rates.py` | Actual sensitivity and specificity at each threshold | `audit/phase5_actual_rates.json` | Table 3 |
| `phase5_supplement.py` | Baselines and calibration of labeled repair | `audit/phase5_supplement.json` | Tables S2 and S4 |
| `phase5_excluded_draws.py` | Share of draws without accepted AF | `audit/phase5_excluded_draws.json` | Section 3.8 |
| `phase6_tables.py` | Builds all tables from `audit/` | tables in Markdown | Tables 1 to 4, Tables S1 to S12 |
| `phase6_figures.py` | Draws the four figures | `figure1_primary_estimand`, `figure2_referral`, `figure3_labels_needed`, `figure4_chapman_negatives` (PNG and PDF); `audit/phase6_figure4.json` | Figures 1 to 4, Table S11 |
| `phase7_posthoc.py` | Post hoc analyses (not registered) | `audit/phase7_posthoc.json` | Tables S9 and S10 |

`phase6_tables.py` numbers the Q2/Q3 table as Table 5; in the submitted manuscript it is Table S12. Table S13 (TRIPOD+AI checklist) is written by hand.

## Settings

All settings are constants at the top of each script. There is no hyperparameter search and no separate configuration file.

| Setting | Value | Where |
|---|---|---|
| Partition seed; partition shares (train, early stopping, threshold, internal test) | 20261109; 0.70, 0.10, 0.10, 0.10 | `scripts/phase3_splits.py` |
| Window, sampling rate, band-pass | central 7 s at 400 Hz; 0.5–40 Hz | `scripts/phase3_signal.py` |
| Architectures | kernel 17, dropout 0.2, downsampling 4; ResNet filters 64, 128, 196, 256, 320; CNN-BiGRU filters 64, 128, 196 and a 2-layer GRU with 128 units | `scripts/phase4_models.py` |
| Training seeds | 1, 2, 3, 4, 5 | `scripts/phase4_train.py` |
| Optimizer and schedule | Adam, learning rate 0.001, batch 64; learning rate divided by 10 after 3 epochs without improvement; stop after 7; at most 40 epochs | `scripts/phase4_train.py` |
| Referral target; threshold specificity; sensitivity analysis | 20%; 95%; 90% sensitivity | `scripts/phase5_evaluate.py` |
| Target sample sizes m; draws; bootstrap replicates | 250, 500, 1000, 2000 (primary 500); 1000; 2000 | `scripts/phase5_evaluate.py` |
| Margin; t critical value; evaluation seed | ±5 points; 2.776; 20261109 | `scripts/phase5_evaluate.py` |

## Data

ECG recordings are not included, because of their size and the providers' licenses. Download each source from its official page and place the files as shown.

| Source | Official download | Expected file |
|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | `data/ptb-xl/ptb-xl-1.0.3.zip` |
| Chapman-Shaoxing (released with Ningbo) 1.0.0 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip` |
| Challenge 2021 file list (to separate Chapman-Shaoxing from Ningbo) | https://physionet.org/content/challenge-2021/1.0.3/ | `data/challenge-2021/SHA256SUMS.txt` |
| SPH | https://doi.org/10.6084/m9.figshare.c.5779802 | `data/sph/metadata.csv`, `data/sph/records.tar.gz` |
| CODE-15% (parts 0 and 1) | https://doi.org/10.5281/zenodo.4916206 | `data/code-15/exams.csv`, `data/code-15/hdf5/exams_part0.hdf5`, `data/code-15/hdf5/exams_part1.hdf5` |
| Georgia and CPSC 2018 (PhysioNet/CinC Challenge 2020) | https://physionet.org/content/challenge-2020/1.0.2/ | `data/challenge-2020/challenge-2020-1.0.2.zip` |
| PTB-XL+ 1.0.1 (data audit only) | https://physionet.org/content/ptb-xl-plus/1.0.1/ | `data/ptb-xl-plus/ptb-xl-plus-1.0.1.zip` |
| CODE-test (data audit only) | https://doi.org/10.5281/zenodo.3765780 | `data/code-test/extracted/data/ecg_tracings.hdf5` |

Licenses: PTB-XL, Chapman-Shaoxing, the Challenge sources and CODE-15% under CC BY 4.0; SPH under CC0.

**Partitions.** The record-level partition lists are not published, because they contain record and patient identifiers. `scripts/phase3_splits.py` generates them deterministically (fixed seed 20261109), and `scripts/phase3_verify.py` writes their SHA-256 fingerprint. A rebuild has the same partitions only if its fingerprint matches the published one in `audit/phase3_verification.json`: `c8873f25f54d480f37a11d53c86321555c1414b925b66a389e9df5cad78474e2`.

**Not included:** trained weights, per-record predictions and record-level tables, because record-level outputs can be linked to identifiers in public metadata. Where two audit files listed example records, the examples are replaced by counts.

## Reproducing the analysis

Run from the repository root. `data/`, `models/` and `predictions/` are created locally.

**1. Environment**

```bash
conda create -n ecgresearch python=3.11
conda activate ecgresearch
pip install -r requirements.txt
for t in tests/test_*.py; do python -I "$t"; done
```

**2. Data:** download the sources into `data/` as in the table above.

**3. Data audit, cohort and preprocessing**

```bash
python -I scripts/phase1_audit.py data audit/phase1_inventory.json
python -I scripts/phase1_chapman_ningbo.py data audit/chapman_ningbo.json
python -I scripts/phase1_challenge2020_checks.py audit data audit
python -I scripts/phase1_challenge2020_checks.py overlap data audit
python -I scripts/phase2_cohort_flow.py data audit/phase2_cohort_flow.json
python -I scripts/phase3_preprocess.py data audit data/processed
python -I scripts/phase3_verify.py audit data/processed
```

The other `phase1_*` scripts reproduce the remaining audit files and are not needed for the later steps.

**4. Training (45 models)**

```bash
python -I scripts/phase4_train.py data/processed . --run all all all
python -I scripts/phase4_verify_outputs.py data/processed . audit
```

**5. Evaluation: abstention, unlabeled and labeled repair, intervals**

```bash
python -I scripts/phase5_evaluate.py data/processed . audit/phase5_results.json
python -I scripts/phase5_actual_rates.py data/processed . audit/phase5_actual_rates.json
python -I scripts/phase5_supplement.py data/processed . audit/phase5_supplement.json
python -I scripts/phase5_excluded_draws.py data/processed . audit/phase5_excluded_draws.json
python -I scripts/phase7_posthoc.py data/processed . data audit/phase7_posthoc.json
```

**6. Tables and figures**

```bash
python -I scripts/phase6_figures.py data/processed . audit figures
python -I scripts/phase6_tables.py audit tables.md
```

## Hardware and time

| Item | Value |
|---|---|
| Machine | Apple M5 Pro, 48 GB unified memory |
| Accelerator | Apple MPS (PyTorch); the code falls back to CPU. CUDA was not used |
| Python and main packages | Python 3.11.18, PyTorch 2.15.0, NumPy 2.2.6, SciPy 1.17.1, pandas 3.1.1, scikit-learn 1.9.1, wfdb 4.3.1, NeuroKit2 0.3.0 |
| Training time | 55.2 model-hours for the 45 models |

Exact numerical reproducibility on MPS is not guaranteed, so retrained models may differ slightly from the published results.

## License

Code: MIT (see `LICENSE`). The ECG data remain under the licenses of their providers.
