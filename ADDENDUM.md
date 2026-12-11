# Addendum 1 to the preregistration at https://osf.io/qm6w2

Status: deposited before any model was trained. Up to this deposit, no ECG record has passed through any neural network. The model and training code has been run only on random numbers, for unit tests and speed measurement.

What had been done on the ECG data when this addendum was written: the data audit and cohort construction disclosed in the original registration, and the construction of the preprocessed signal store and the fixed partitions listed below. These steps used labels only for cohort flags and for stratifying partitions. No outcome analysis has been run.

## Why this addendum exists

The registered protocol specifies the questions, estimands, margins, policies, sources and cohort rules. It states "one filter and per-record normalisation" without values and does not specify the network or training settings. This addendum fixes those details, and it adds one sensitivity arm. Everything else in the protocol is unchanged.

## 1. Preprocessing

Fixed in `PIPELINE.md`, deposited with this addendum. In brief: 400 Hz; central 7 s after removing padding; per-lead mean removal; zero-phase Butterworth band-pass 0.5-40 Hz, order 3; division by one standard deviation computed over the whole record. No statistic is estimated across records. CODE-15 files carry no gain, so its amplitude unit is not confirmed; per-record normalisation removes the effect of scale on model input.

## 2. Primary model

1D ResNet, used for all registered analyses (25 models: 5 configurations x 5 seeds).

| Item | Value |
|---|---|
| Input | 12 leads x 2800 samples |
| Stem | Convolution, 64 filters, kernel 17, batch norm, ReLU |
| Blocks | 4 residual blocks, filters 128, 196, 256, 320, downsampling by 4 in each, dropout 0.2 |
| Output | Flatten 11 steps x 320 channels, then one linear layer giving one logit |
| Parameters | 6,783,585 |

The design is inspired by Ribeiro et al. 2020 and is not a reproduction of it.

## 3. Training settings

The same settings are used for every model. There is no hyperparameter search, and no setting will be tuned for any architecture, fold or source.

| Item | Value |
|---|---|
| Loss | Binary cross-entropy, no class weights |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64, shuffled each epoch |
| Source balancing | None. Records are sampled uniformly from the training partition |
| Augmentation | None |
| Learning-rate schedule | Multiply by 0.1 after 3 epochs without improvement |
| Stopping | At most 40 epochs, patience 7, keep the best epoch |
| Stopping metric | Binary cross-entropy on the early-stopping partition, averaged within each training source and then across sources |
| Seeds | 1 to 5. They change initialisation and data order only; the partition is fixed |
| Software | PyTorch 2.15.0 on Apple MPS. Exact numerical reproducibility on MPS is not guaranteed |

Partition assignment SHA-256: `c8873f25f54d480f37a11d53c86321555c1414b925b66a389e9df5cad78474e2`.

## 4. Sensitivity arm (amendment to the registered count of 25 models)

The registered protocol specifies 25 models. This addendum adds 20 models of a second architecture, as a sensitivity analysis on architecture dependence.

| Item | Value |
|---|---|
| Architecture | CNN-BiGRU: the same stem, 2 residual blocks (filters 128, 196, downsampling by 4), then a 2-layer bidirectional GRU with 128 units per direction and dropout 0.2, mean over time, one linear layer |
| Parameters | 2,092,193 |
| Models | 4 leave-one-source-out folds x 5 seeds. The model for Georgia and CPSC is not trained for this arm |
| Settings | Section 3, unchanged. Shared settings may disadvantage this architecture, and this will be stated as a limitation |
| Outcomes | R_s, ΔSpec_s and G_s only, at m = 500 and 20% simulated referral, by the same procedure as the ResNet analysis |

Rules:

- The arm is trained unconditionally. It will be completed whatever the ResNet results are.
- Held-out-source metrics are not computed for either architecture until all 45 models have been trained.
- The ResNet is the primary analysis in every case. The second architecture cannot replace it, whatever its results.
- The two architectures are not ranked by performance and not combined in an ensemble.
- No third architecture will be added. If a reviewer requests one, it will be labelled post hoc.

Reporting: a per-source table comparing both architectures on R_s, ΔSpec_s, G_s and the sufficiency classification appears in the main text. The abstract states that the conclusion depends on the model only when a source moves between "sufficient" and "not sufficient" across architectures. A move to or from "inconclusive" does not trigger this statement. Agreement between two architectures will not be described as generality across models.

## 5. Clarifications and limits on claims

- The subgroup minimum of 20 AF cases applies to the denominator of each metric. For FNR_acc that is AF among accepted records, so a subgroup value is reported only when at least 20 AF records are accepted.
- Absolute FNR_acc of both policies is shown beside every R_s. R_s alone does not show the level of missed AF.
- Conclusions are limited to the tested models, m and referral rate. Example wording: "For this prespecified 1D ResNet, at m=500 and a simulated 20% referral rate, the unlabeled policy met the prespecified margins in source s against a full-label reference."
- Results come from retrospective public datasets and simulated referral. They are statements about model outputs against reference labels and not about clinical outcomes.

## 6. File fingerprints

SHA-256 of each deposited file, as bundled in `code_bundle.zip` and alongside this addendum.

| File | SHA-256 |
|---|---|
| `PROTOCOL.md` | `ae28b0d59e1063cb551722cee21cc997e9af920c1696c4015ea9b3df8f3a0eb6` |
| `scripts/phase1_adjudicate_overlap.py` | `4cda2d036f72196d1db69cd59a6365495f787804c1d01db9a9dfa3cb30e2c34b` |
| `scripts/phase1_audit.py` | `c49c5aca0db19af55229b0b7264e235b193e08afdf1e4831925555c3f15b82d8` |
| `scripts/phase1_challenge2020_checks.py` | `42b58c7d853071803392fb7167b0ad33dec9e7ebe4a2003132a2fc9a04f0d071` |
| `scripts/phase1_challenge_label_versions.py` | `acaf0a39c08f675d0141fdf7cada2148bed500509823cec330a72f721464129a` |
| `scripts/phase1_chapman_ningbo.py` | `862987ce3d2da77fe0da000268a7346600e1c1965a7c7d96142660464483be21` |
| `scripts/phase1_code_checks.py` | `b93e7374b34ad5a0413f9e9c2723c4e9848cd0620fedc8a80fbc8166a9072c56` |
| `scripts/phase1_signal_checks.py` | `f1955f2a7da5f8c0beec71a9939891c8326a7bc853afade42d76f87facfe77f7` |
| `scripts/phase1_validate_delineation.py` | `27efc60eee3b710dd6e90f0b0bd5edf9ad979d97692f3da35727f910748cf7c1` |
| `scripts/phase2_cohort_flow.py` | `d549aa761b7ee054cde95373b0ad77231972f42dacba58f555a572b14f6efd53` |
| `scripts/phase2_sesoi_simulation.py` | `0fa2b68b683331842c4f7703f45a8b65e107bdb2b86dfcf39b5f56381f30768f` |
| `scripts/phase3_preprocess.py` | `53f57022cae0f8dcf927522de8998ce339d6534f47abccb6cdc88055a0a4c0b1` |
| `scripts/phase3_signal.py` | `a0598362aa62dea2f2aaa2c0b3a8fc30601ba7186d7900c40da6ac243b32a469` |
| `scripts/phase3_splits.py` | `e09a13c0e249c26861e9ee792bc873581b845ffbc95d36861ce7f6e7d43acfc9` |
| `scripts/phase3_verify.py` | `7c611561666cf991a4c754d628d2c93ba349576fda6d7c9996558b724124a268` |
| `scripts/phase4_models.py` | `9e8dccfb57656a494eabb39eac23467d45766a71f5e35168b9af3905c2d9150e` |
| `scripts/phase4_train.py` | `9d8c0a315b8a4280d9dde16239196f75663c9bff218f59a76a067d16bea8ae4f` |
| `tests/test_phase3.py` | `4b789e8762f7f394b6145a1cfcd55328ce8f9f4d5a872e80d7a76775fd721667` |
| `tests/test_phase4.py` | `b80e2183f5493a795cdd63809dcc6062c99b13d1ad46d6fd3cd5cd1fe0134556` |
| `audit/phase3_verification.json` | `845862470621a0076c22c27ff02170dfb88743479e9eeec8478d60bac1ac5f28` |
| `requirements.txt` | `ab44e5d115be34aa3435062b3add130cdac1a1a8b460f00fa62577313e228deb` |
| `PIPELINE.md` | `55e717437f62571f7ecee14a3858b0bf91e722c82bf7fe85043c988268efbd33` |
