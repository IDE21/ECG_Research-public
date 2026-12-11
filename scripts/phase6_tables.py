"""Build the manuscript tables from the result files, so that no number is copied by hand.

Usage: python scripts/phase6_tables.py <audit_dir> <out_md>
"""
import json
import pathlib
import re
import sys

UNITS = ("ptb-xl", "chapman", "sph", "code-15", "georgia", "cpsc")
NAMES = {"ptb-xl": "PTB-XL", "chapman": "Chapman-Shaoxing", "sph": "SPH", "code-15": "CODE-15%", "georgia": "Georgia*", "cpsc": "CPSC 2018*",
         "all-primary": "all four primary sources"}
ARCH = {"resnet": "ResNet", "cnn_bigru": "CNN-BiGRU"}


LABEL_PROVENANCE = """## Table S1. Provenance of the AF labels, as described by the data providers (no label was re-adjudicated for this study)

Reference numbers follow the manuscript. Text is a summary of the cited descriptions, not an assessment of label accuracy.

| Source | How the diagnostic labels were produced | Independent second reading |
|---|---|---|
| PTB-XL [11] | Routine reports annotated with SCP-ECG statements. Of all records, the initial report was a manual interpretation by a cardiologist for 67.13%, an automatic interpretation by the recording device for 31.2% (4.45% of all records validated by a cardiologist, 26.75% with incomplete information on validation), and missing for 1.67%. | Partial: a second independent cardiologist could revise the statements; the providers state that a large fraction of records went through this step but that no precise record was kept. The conservative `validated_by_human` flag is true for 73.7% of records. |
| Chapman-Shaoxing [12] | A licensed physician labelled the rhythm and other conditions. | Yes: another licensed physician performed a secondary validation, and a senior physician decided disagreements. The provider's own analysis grouped AF with atrial flutter; this study did not. |
| SPH [13] | The responsible cardiologist made the clinical diagnosis with the patient record available; an experienced cardiologist re-checked and corrected all original statements, which were converted by rules to AHA standardized statements. Records of poor quality (by visual inspection) and records with untranslatable statements were excluded. | One re-check of all statements by an experienced cardiologist; no adjudication process is described. |
| CODE-15% [14] | A stratified sample of 15% of patients of the CODE study; the repository does not describe the labelling. For the CODE training data, labels combined cardiologist text reports (extracted semi-automatically) with automatic Glasgow (Uni-G) statements and Minnesota codes, accepting an abnormality when the report and one automatic classifier agreed, with further rules for remaining disagreements [1]. Whether CODE-15% labels follow exactly this procedure is not stated. | No adjudication described for the training data. The separate test set of the CODE paper (not used here) was annotated independently by two certified cardiologists, with a senior specialist deciding disagreements; their agreement on AF was kappa 0.831. |
| Georgia, CPSC 2018 [16] | The Challenge describes label quality only across all its sources: machine-generated, over-read by a single cardiologist, or adjudicated by several cardiologists. Per-source procedures were not verified for this study. | Not established. |"""


CODE_NAMES = {"SVT": "supraventricular tachycardia", "ST": "sinus tachycardia", "STTC": "ST-T change", "TWC": "T-wave change",
              "AT": "atrial tachycardia", "SB": "sinus bradycardia", "RBBB": "right bundle branch block", "APB": "atrial premature beats",
              "STDD": "ST depression", "1AVB": "first-degree AV block", "ARS": "right axis shift", "LFBBB": "left anterior fascicular block",
              "ALS": "left axis shift", "VPB": "ventricular premature beats", "55827005": "code 55827005, not in the provider's code table"}
ARCH_NAMES = {"resnet": "ResNet", "cnn_bigru": "CNN-BiGRU"}
FOLD_NAMES = {"ptb-xl": "PTB-XL", "chapman": "Chapman-Shaoxing", "sph": "SPH", "code-15": "CODE-15%", "all-primary": "all four (external)"}


def posthoc_tables(ph):
    rows = []
    for arch, folds in ph["internal_age_gap"].items():
        for fold, units in folds.items():
            for unit, g in units.items():
                rows.append([ARCH_NAMES[arch], FOLD_NAMES[fold], NAMES[unit], pt(g["all"]["G_single_mean"]),
                             pt(g["age_lt_65"]["G_single_mean"]), pt(g["age_ge_65"]["G_single_mean"]),
                             f"{g['all']['records']:,}", str(g["all"]["af"])])
    s10 = ("## Table S9. Post hoc: abstention gap G of the frozen policy on the internal test partition of each training source, by age "
           "(seed mean, percentage points; not registered, descriptive, no intervals)\n\n"
           "Held-out fold: the source left out of training; internal test records of the other sources have no change of source. "
           "The registered internal G pools these sources. Records without age are counted under 'all' only.\n\n"
           + table(["Model", "Held-out fold", "Training source", "G, all", "G, age < 65", "G, age ≥ 65", "Records", "AF"], rows))
    rows = []
    for arch, v in ph["chapman_negatives_by_code"].items():
        rows.append([ARCH_NAMES[arch], "all negatives", f"{v['negatives']:,}", f"{v['pct_above_t_single_mean']:.1f}", f"{v['pct_above_t_ensemble']:.1f}", "100"])
        for code, x in list(v["by_code"].items())[:8]:
            rows.append([ARCH_NAMES[arch], f"{code} ({CODE_NAMES.get(code, code)})", f"{x['negatives']:,}", f"{x['pct_above_t_single_mean']:.1f}",
                         f"{x['pct_above_t_ensemble']:.1f}", f"{x['share_of_all_negatives_above_t_single_mean_pct']:.1f}"])
    s11 = ("## Table S10. Post hoc: Chapman-Shaoxing negatives on B_s by the source's condition codes, relative to the frozen threshold "
           "(not registered, descriptive; the eight codes contributing most to negatives above t)\n\n"
           "Codes co-occur, so the last column does not sum to 100. Codes with fewer than 30 negatives are not shown.\n\n"
           + table(["Model", "Code", "Negatives", "% above t, seed mean", "% above t, ensemble", "% of all negatives above t (seed mean)"], rows))
    return [s10, s11]


SUBSCRIPTS = ((r"G_s\^rw", "G~s~^rw^"), (r"G\^rw", "G^rw^"), (r"S²_seed", "S²~seed~"), (r"ΔSpec_s", "ΔSpec~s~"), (r"FNR_acc", "FNR~acc~"),
              (r"π_ref", "π~ref~"), (r"π_s\b", "π~s~"), (r"\b([RABG])_s\b", r"\1~s~"))


def subscripts(text):
    """Pandoc subscript and superscript markup for the estimand symbols, outside code spans."""
    parts = re.split(r"(`[^`]*`)", text)
    for i, part in enumerate(parts):
        if not part.startswith("`"):
            for pattern, repl in SUBSCRIPTS:
                part = re.sub(pattern, repl, part)
            parts[i] = part
    return "".join(parts)


def pt(x, digits=1, sign=True):
    if x is None:
        return "NA"
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return text.lstrip("+-") if float(text) == 0 else text  # a value that rounds to zero carries no sign


def rate(x):
    """A percentage, shown as >99.9 rather than rounded up to 100.0."""
    return ">99.9" if 99.95 <= x < 100 else f"{x:.1f}"


def ci(entry, digits=1):
    return f"{pt(entry['estimate'], digits)} ({pt(entry['ci'][0], digits)} to {pt(entry['ci'][1], digits)})"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def plain(name):
    return NAMES[name].rstrip("*")


def main(audit, out_path):
    results = json.loads((audit / "phase5_results.json").read_text())["results"]
    supplement = json.loads((audit / "phase5_supplement.json").read_text())
    actual = json.loads((audit / "phase5_actual_rates.json").read_text())["results"]
    cohort = json.loads((audit / "phase3_verification.json").read_text())["counts_vs_protocol"]
    main_parts, supp_parts = [], []

    rows = []
    for u in UNITS:
        a, b, af = cohort[u]["found"]
        rows.append([NAMES[u], f"{a:,}", f"{b:,}", f"{af:,}", f"{100 * af / b:.2f}%", "held out in rotation" if "*" not in NAMES[u] else "external sensitivity only"])
    main_parts.append("## Table 1. Cohort after the registered rules\n\nA_s: records passing signal checks, the denominator for referral. B_s: records also passing label rules, the denominator for error rates.\n\n"
                      + table(["Source", "A_s", "B_s", "AF in B_s", "AF prevalence", "Role"], rows))

    for which, number, target in (("single", "Table 2", main_parts), ("ensemble", "Table S3", supp_parts)):
        rows = []
        for u in UNITS:
            for arch in ("resnet", "cnn_bigru"):
                if u not in results[arch]:
                    continue
                x = results[arch][u]
                fnr = x["absolute_fnr_accepted_pct"][which]
                rows.append([NAMES[u], ARCH[arch], ci(x["P_R"][which]), ci(x["P_dspec"][which]), x["P_R"][which]["class"],
                             f"{fnr['unlabeled']:.1f} / {fnr['oracle']:.1f}", f"{x['defined']['accepted_af_frozen'][which]:.0f}"])
        label = "seed mean of five single models; the registered primary analysis is the ResNet on the four primary sources" if which == "single" else "five-seed ensemble"
        target.append(f"## {number}. Primary estimand at m = 500 and 20% simulated referral ({label})\n\n"
                      "R_s: FNR among accepted records, unlabeled repair minus full-label reference, in percentage points. ΔSpec_s: specificity among accepted records, same difference. "
                      "Intervals: 95%, protocol rule. Sufficient: upper bound of R_s at most +5 and lower bound of ΔSpec_s at least −5.\n\n"
                      + table(["Source", "Model", "R_s (95% CI)", "ΔSpec_s (95% CI)", "Classification", "Absolute FNR_acc %, unlabeled / reference", "Accepted AF, frozen policy"], rows))

    rows = []
    for u in UNITS:
        for arch in ("resnet", "cnn_bigru"):
            if u not in actual[arch]:
                continue
            a, e = actual[arch][u]["single"], actual[arch][u]["ensemble"]
            p = a["labelled_p5_p95_specificity"]
            rows.append([NAMES[u], ARCH[arch], f"{rate(a['frozen'][0])} / {rate(a['frozen'][1])}", f"{rate(e['frozen'][0])} / {rate(e['frozen'][1])}",
                         f"{rate(a['labelled_median'][0])} / {rate(a['labelled_median'][1])} ({p[0]:.1f} to {p[1]:.1f})",
                         f"{rate(a['reference'][0])} / {rate(a['reference'][1])}",
                         ", ".join(f"{plain(k)} {v:.1f}" for k, v in a["threshold_partition_specificity_by_source"].items())])
    main_parts.append("## Table 3. Actual sensitivity / specificity (%) on B_s at each policy's decision threshold\n\n"
                      "Registered in the protocol and omitted by the evaluation code; computed after the primary run from the same saved predictions, without retraining or new inference. "
                      "The frozen threshold is also the threshold of unlabeled repair. Labelled: median over 1000 draws at m = 500 (seed mean), with the 5th to 95th percentile of specificity. "
                      "Last column: specificity of the frozen threshold on the threshold partition of each training source, whose source-weighted mean is 95% by construction.\n\n"
                      + table(["Source", "Model", "Frozen, seed mean", "Frozen, ensemble", "Labelled, m = 500", "Full-label reference, seed mean", "Training sources: specificity on threshold partition"], rows))

    rows = []
    for u in UNITS:
        for arch in ("resnet", "cnn_bigru"):
            if u not in results[arch]:
                continue
            x = results[arch][u]
            rows.append([NAMES[u], ARCH[arch], ci(x["Q1_G"]["single"]), x["Q1_G"]["single"]["class"], ci(x["Q1_G"]["ensemble"]), x["Q1_G"]["ensemble"]["class"]])
    internal = "; ".join(ARCH[a] + ": " + ", ".join(f"fold {NAMES[k].rstrip('*')} {pt(v['single'])}" for k, v in results[a]["internal_G"].items())
                         for a in ("resnet", "cnn_bigru"))
    main_parts.append("## Table 4. Q1: abstention gap G_s with the decision threshold and abstention cut frozen on training sources\n\n"
                      "G_s: referral on A_s minus the 20% target, in points. Single: mean of G_s over five seeds. Intervals: 95%, protocol rule. "
                      "Within margin: whole interval inside ±5 points; outside margin: whole interval beyond ±5 points; otherwise inconclusive.\n\n"
                      + table(["Source", "Model", "G_s single (95% CI)", "Class", "G_s ensemble (95% CI)", "Class"], rows)
                      + f"\n\nG_s on the internal test partitions of the training sources (B_s records; each fold named by its held-out source), single models: {internal}.")

    rows = []
    for u in UNITS:
        x = results["resnet"][u]
        for m in ("250", "500", "1000", "2000"):
            e = x["curves"][m]["single"]
            q2 = e["Q2_referral_unlabeled_pct"]
            d = e["Q3_paired_R_unlabeled_minus_labelled"]
            rows.append([NAMES[u], m, f"{q2['p5']:.1f} to {q2['p95']:.1f}", f"±{e['Q2_expected_half_width_pct']:.1f}",
                         f"{e['share_within_margin_unlabeled']:.3f}", f"{e['share_within_margin_labelled']:.3f}",
                         f"{pt(d['median'])} ({pt(d['p5'])} to {pt(d['p95'])})"])
    closing = "; ".join(f"{NAMES[u]} {results['resnet'][u]['Q3_smallest_m_closing']['single']}" for u in UNITS)
    main_parts.append("## Table 5. Q2 and Q3 by number of target records m (ResNet, seed mean, 1000 draws)\n\n"
                      "Share within margins: proportion of draws with R_s ≤ +5 and ΔSpec_s ≥ −5, computed on the seed-mean values of each draw. Q3 criterion: share ≥ 0.950 for labelled repair.\n\n"
                      + table(["Source", "m", "Unlabeled referral P5 to P95 (%)", "Expected half-width", "Share within margins, unlabeled", "Share within margins, labelled", "R(unlabeled) − R(labelled), median (P5 to P95)"], rows)
                      + f"\n\nSmallest m meeting the Q3 criterion (ResNet, seed mean): {closing}.")

    rows = []
    for u in UNITS:
        for arch in ("resnet", "cnn_bigru"):
            if u not in results[arch]:
                continue
            x = results[arch][u]
            rows.append([NAMES[u], ARCH[arch], f"{100 * x['prevalence_b']:.1f} / {100 * x['reference_prevalence']:.1f}", pt(x["G_on_B_unweighted"]["single"]),
                         ci(x["Q4_G_reweighted"]["single"]), ci(x["Q4_prevalence_effect"]["single"]),
                         f"{x['Q5_abs_G']['single']['estimate']:.1f} / {x['Q5_abs_G']['ensemble']['estimate']:.1f}",
                         f"{x['Q5_scaled_brier']['single']['estimate']:.3f} / {x['Q5_scaled_brier']['ensemble']['estimate']:.3f}"])
    supp_parts.append("## Table S5. Q4 prevalence and Q5 ensemble (single models are seed means)\n\n"
                      "G on B_s: referral on B_s minus 20, without weights. G_s^rw: the same after reweighting B_s to the training AF prevalence. "
                      "The registered prevalence effect is G_s (on A_s, Table 4) minus G_s^rw (on B_s); comparing G on B_s with G_s^rw isolates prevalence on one denominator. "
                      "Mean absolute G_s (single) is the mean over seeds of each seed's absolute G_s, which can exceed the absolute value of the seed-mean G_s.\n\n"
                      + table(["Source", "Model", "AF % target / training", "G on B_s", "G_s^rw (95% CI)", "Prevalence effect G_s − G_s^rw (95% CI)", "Mean absolute G_s: seeds / ensemble", "Scaled Brier single / ensemble"], rows))

    rows = []
    for u in UNITS:
        b = supplement["baselines"][u]
        ens = b["ensemble_auroc"]
        rows.append([NAMES[u], f"{b['age_sex_auroc']:.3f}", f"{b['rr_cv_auroc']:.3f}", f"{b['rr_rule_sensitivity_pct']:.1f} / {b['rr_rule_specificity_pct']:.1f}",
                     b["rr_peak_detection_failed"], f"{ens['resnet']:.4f}", f"{ens['cnn_bigru']:.4f}" if "cnn_bigru" in ens else "not trained"])
    supp_parts.append("## Table S2. Discrimination on B_s of each held-out source: baselines and ensembles (AUROC; baselines specified after the primary run)\n\n"
                      + table(["Source", "Age and sex", "RR irregularity (CV)", "RR rule CV > 0.10, sensitivity / specificity %", "Peak detection failed", "ResNet ensemble", "CNN-BiGRU ensemble"], rows))

    rows = []
    for u in UNITS:
        s = results["resnet"][u]["secondary"]
        sens = s["t_at_90pct_sensitivity"]["single"]
        row = [NAMES[u], pt(sens["G"]), pt(sens["R"]), f"{sens['accepted_af_frozen']:.0f}"]
        ex = s.get("exchangeability_oldest_500")
        row.append(f"{ex['single']['referral_pct']:.1f}% / R {pt(ex['single']['R'])}" if ex else "—")
        for key in ("af_with_sinus_kept", "afl_as_negative", "sph_10s_only"):
            v = s.get(key)
            row.append(f"R {pt(v['single']['R'])}, ΔSpec {pt(v['single']['dspec'])}" if v else "—")
        rows.append(row)
    supp_parts.append("## Table S6. Sensitivity analyses (ResNet, seed mean, descriptive point estimates)\n\n"
                      + table(["Source", "G_s, t at 90% sensitivity", "R_s, t at 90% sensitivity", "Accepted AF, t at 90% sensitivity",
                               "Oldest 500: referral on newer / R_s", "AF with sinus kept", "AFL as negative", "SPH 10 s only"], rows))

    rows = []
    for u in UNITS:
        sg = results["resnet"][u]["secondary"]["subgroups"]
        for k in ("sex_F", "sex_M", "age_lt_65", "age_ge_65"):
            v = sg[k]
            if v["reported"]:
                rows.append([NAMES[u], {"sex_F": "sex F", "sex_M": "sex M", "age_lt_65": "age < 65", "age_ge_65": "age ≥ 65"}.get(k, k), v["af_b"], pt(v["single"]["G"]),
                             pt(v["single"]["fnr_frozen"], sign=False), pt(v["single"]["fnr_oracle"], sign=False), pt(v["ensemble"]["calibration_in_the_large_pct"], 2)])
    supp_parts.append("## Table S7. Subgroups (ResNet, seed mean; frozen and reference policies with whole-source parameters; descriptive, without intervals)\n\n"
                      + table(["Source", "Group", "AF in B_s", "G_s", "FNR_acc frozen %", "FNR_acc reference %", "Calibration in the large, ensemble (points)"], rows))

    rows = []
    sites = results["resnet"]["ptb-xl"]["secondary"]["ptbxl_sites_devices"]
    for k, v in sorted(sites.items()):
        if v["reported"]:
            kind, name = k.split("_", 1)
            rows.append([kind, re.sub(r"\s+", " ", name.replace(".0", "")).strip(), v["af_b"], pt(v["single"]["G"]),
                         pt(v["single"]["fnr_frozen"], sign=False), pt(v["single"]["fnr_oracle"], sign=False)])
    hidden = sum(1 for v in sites.values() if not v["reported"])
    supp_parts.append("## Table S8. PTB-XL sites and devices with at least 50 AF (ResNet, seed mean, exploratory, as registered)\n\n"
                      "FNR_acc is shown when at least 50 AF were accepted.\n\n"
                      + table(["Group", "Name", "AF in B_s", "G_s", "FNR_acc frozen %", "FNR_acc reference %"], rows)
                      + f"\n\n{hidden} site or device groups had fewer than 50 AF and are not reported.")

    rows = []
    for arch, units in supplement["calibration"].items():
        for u in UNITS:
            if u not in units:
                continue
            for label in ("single", "ensemble"):
                e = units[u][label]["500"]
                rows.append([NAMES[u], ARCH[arch], label, pt(e["citl_before_pct"]["median"], 2), pt(e["citl_after_pct"]["median"], 2),
                             f"{e['scaled_brier_before']['median']:.3f}", f"{e['scaled_brier_after']['median']:.3f}", f"{e['share_with_slope']:.2f}"])
    supp_parts.append("## Table S4. Calibration of the labelled policy at m = 500 (median over 200 draws; specified after the primary run)\n\n"
                      + table(["Source", "Model", "Estimate", "Calibration in the large before", "After", "Scaled Brier before", "After", "Share of draws with slope"], rows))

    supp_parts.append(LABEL_PROVENANCE)

    fig4 = json.loads((audit / "phase6_figure4.json").read_text())
    rows = [[NAMES[u], f"{fig4['n_negatives'][u]:,}", f"{fig4['share_above_t_pct'][u]:.1f}", f"{fig4['share_below_drawn_range_pct'][u]:.1f}",
             f"{fig4['share_above_drawn_range_pct'][u]:.1f}"] for u in ("chapman", "code-15", "ptb-xl", "sph")]
    supp_parts.append(f"## Table S11. Numbers behind Figure 4 (post hoc, descriptive; ResNet ensemble, fold with Chapman-Shaoxing held out; t = {fig4['t']:.2f})\n\n"
                      "Chapman-Shaoxing: negatives on B_s of the held-out source. Training sources: negatives on the threshold partition.\n\n"
                      + table(["Source", "Negatives", "% above t", "% below the drawn range", "% above the drawn range"], rows))
    supp_parts.extend(posthoc_tables(json.loads((audit / "phase7_posthoc.json").read_text())))

    number = lambda part: int(re.match(r"## Table S?(\d+)\.", part).group(1))
    main_parts.sort(key=number)
    supp_parts.sort(key=number)
    text = ("# Tables\n\nGenerated by `scripts/phase6_tables.py` from `audit/`. *External sources: models trained on all four primary sources; ResNet only.\n\n"
            + "\n\n".join(main_parts) + "\n\n# Supplementary tables\n\n" + "\n\n".join(supp_parts) + "\n")
    for uk, us in (("labelled", "labeled"), ("Labelled", "Labeled"), ("labelling", "labeling")):  # American spelling, as in the manuscript
        text = text.replace(uk, us)
    text = subscripts(text)
    pathlib.Path(out_path).write_text(text)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), sys.argv[2])
