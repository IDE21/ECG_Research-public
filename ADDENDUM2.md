# Addendum 2 to the preregistration at https://osf.io/qm6w2

Previous addendum: https://osf.io/txznj (model, training settings and sensitivity arm).

## Status at deposit

- All 45 registered models are trained: 25 ResNet and 20 CNN-BiGRU, with the settings of Addendum 1 unchanged. The two architectures were trained partly in parallel on the same machine to save time. This changes no setting.
- During training, the logits of each held-out source were written to disk, as the training code of Addendum 1 specifies. They have not been analysed. No metric of any held-out source has been computed.
- What has been looked at: training and early-stopping losses, and accuracy, balanced accuracy and AUROC on the early-stopping partition, which contains only training sources.
- An automated check confirmed that each model's saved records match its fold and that no held-out record entered a development partition (`audit/phase4_training_outputs.json`).
- The evaluation code has been run only on synthetic data.

## What this addendum fixes

The registered protocol defines the estimands, policies, margins and interval rule. This addendum fixes the implementation details it leaves open, before the first run on held-out logits. They are listed in `EVALUATION.md` (Arabic) and implemented in `scripts/phase5_evaluate.py`. In brief:

1. Scores are logits. The ensemble is the mean of the five seed probabilities. Temperature scaling of the ensemble is fitted on the threshold partition and used only for Brier and calibration, since it does not change ordering.
2. The decision threshold is the weighted 95th percentile of negative scores on the threshold partition, with equal total weight per training source. A record is positive when its score exceeds the threshold.
3. Confidence is |z − t|. The abstention cut is its unweighted 20th percentile on the threshold partition. Referral is measured on A_s and error rates on B_s.
4. The full-label reference policy takes t from all negatives of B_s and the cut from all of A_s, and is evaluated on the same remaining records as the other policies.
5. Draws take whole clusters in random order without replacement until at least m records, and evaluation uses the remaining records. The same draws are used for all policies, seeds and architectures.
6. The labelled policy takes t from the negatives of B_s in the draw and the cut from all drawn records. Its calibration step is a monotone transform that changes neither, so it does not affect P or Q1 to Q4.
7. Point estimates of R_s and ΔSpec_s are means over 1000 draws at m = 500. Draws with no accepted AF are excluded, and their share is reported with the accepted AF count.
8. The bootstrap has 2000 replicates. Held-out clusters are resampled with replacement; threshold-partition clusters are resampled within strata of source by presence of AF; t, the cut, the reference policy and the temperature are recomputed without retraining. Within each replicate, R_s uses 100 draws.
9. Intervals follow the protocol: the single model is the seed mean with V = bootstrap variance + S²/5; the ensemble is one realisation with V = bootstrap variance + leave-one-seed-out jackknife; interval ± 2.776√V.
10. Q3: "the smallest m that closes the regret" is the smallest m at which at least 95% of draws place the labelled policy within both margins.
11. Q4: π_ref is the AF prevalence of the training partition. The prevalence effect is G_s − G_s^rw as registered; G on B_s without weights is reported beside it.
12. Subgroups are reported when they hold at least 20 AF in B_s, and FNR_acc when at least 20 AF are accepted. PTB-XL sites and devices use 50 AF.
13. Sensitivity analyses are descriptive point estimates: threshold at 90% sensitivity, oldest 500 records by date in PTB-XL and SPH, AF with sinus kept, AFL as negative, SPH 10-second records only.

Not yet implemented, and written before any result is reported: the two baselines (age and sex; RR irregularity) and calibration outputs of the labelled policy. Neither affects P or Q1 to Q5.

Random seed: 20261109.

## File fingerprints

SHA-256 of each file, as bundled in `code_bundle2.zip` and alongside this addendum.

| File | SHA-256 |
|---|---|
| `PROTOCOL.md` | `ae28b0d59e1063cb551722cee21cc997e9af920c1696c4015ea9b3df8f3a0eb6` |
| `ADDENDUM.md` | `f4be6e7db6910bef653a66b69c50bc4e39bcea4569a867a7c6c4af74c4e632b1` |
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
| `scripts/phase4_verify_outputs.py` | `794ce849e026b7f20e714154d4384fa5da058de415450e452b1caba4728cfdca` |
| `scripts/phase5_evaluate.py` | `d53f7b22c63cdecd93b5c1d8faec04ba3f2adbbc9060b57a07c3fdc4ace550e2` |
| `tests/test_phase3.py` | `4b789e8762f7f394b6145a1cfcd55328ce8f9f4d5a872e80d7a76775fd721667` |
| `tests/test_phase4.py` | `b80e2183f5493a795cdd63809dcc6062c99b13d1ad46d6fd3cd5cd1fe0134556` |
| `tests/test_phase5.py` | `33952fb1a1f826513b35da12a617333ca6d2b09c7cf03e3996945dc353e8e2c8` |
| `audit/phase3_verification.json` | `845862470621a0076c22c27ff02170dfb88743479e9eeec8478d60bac1ac5f28` |
| `audit/phase4_training_outputs.json` | `1680c625dabd04e37647ace8b87ab7053ed3fa60ea3dc69e780b4755e7ec07be` |
| `requirements.txt` | `ab44e5d115be34aa3435062b3add130cdac1a1a8b460f00fa62577313e228deb` |
| `PIPELINE.md` | `55e717437f62571f7ecee14a3858b0bf91e722c82bf7fe85043c988268efbd33` |
| `EVALUATION.md` | `87a031728fc2ed1b9b13ea66d5d2a14aeee4f74652336a7cfcdf106d2003b940` |
