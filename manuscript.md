---
title: "Leakage-free machine-learning prediction of suicidal-behaviour screening status among unemployed graduates in Bangladesh: discrimination, calibration, transportability and a minimal screening set"
author: "[Author names and affiliations to be added]"
---

**Reporting guideline:** TRIPOD+AI. **Data:** Zenodo 10.5281/zenodo.19020347 (CC BY 4.0). **Code:** accompanying repository (see Declarations).

# Abstract

**Background.** Graduate unemployment is a recognised stressor for mental-health problems in South Asia, but prediction studies rarely report calibration, clinical utility or transportability, and resampling before data splitting can inflate accuracy.

**Methods.** We re-analysed an open survey of 416 Bangladeshi graduates (DASS-21, Insomnia Severity Index [ISI], Suicidal Behaviors Questionnaire-Revised [SBQ-R]; outcome SBQ-R ≥ 8, 26.7%). Regularised logistic regression, elastic-net, random forest and XGBoost were compared with repeated nested cross-validation in which all data-dependent steps were confined to training folds. We report discrimination, calibration, net benefit, optimism correction, internal-external validation and a leakage demonstration.

**Results.** Logistic regression with all predictors reached a cross-validated AUC of 0.841 (95% CI 0.796–0.886), calibration slope 1.02 and optimism-corrected AUC 0.849; random forest and XGBoost were no better. Insomnia and anxiety scores carried nearly all the signal (AUC 0.832 together; sociodemographic variables alone, 0.707). At 80% training sensitivity, specificity was 0.74 and negative predictive value 0.91. Discrimination held across held-out clusters (AUC 0.79–0.93) but calibration did not. Applying ADASYN before splitting raised random-forest AUC from 0.84 to 0.91 spuriously.

**Conclusions.** Simple models match complex learners, and insomnia and anxiety screening carry most of the predictive information. Data come from a single convenience sample, so independent external validation is required and the models must not be used for individual risk assessment.

**Keywords:** suicidal behaviour; machine learning; unemployment; Bangladesh; calibration; insomnia

## Key Practitioner Message

- Insomnia (ISI) and anxiety (DASS-21) scores identified most of the SBQ-R screen-positive graduates; a brief ISI + anxiety screen performed almost as well as a full model with all sociodemographic variables.
- A negative result on the model-based screen at an 80%-sensitivity threshold ruled out SBQ-R positivity about nine times in ten, but only about half of screen-positives were true positives, so a positive result calls for clinical assessment, not a conclusion.
- Absolute risk estimates varied between subgroups; any service using such a tool would need local calibration and prospective evaluation first.

# 1. Introduction

Suicide is a leading cause of death among young adults worldwide, and unemployment is an established risk marker. Bangladesh has a large cohort of educated young people who cannot find work matching their qualifications, and recent cross-sectional work has linked this group to elevated depression, anxiety, insomnia and suicidal behaviours. A 2025 preprint applied seven machine-learning classifiers to a survey of 416 unemployed graduates and reported a best hold-out ROC-AUC of about 0.80 for SBQ-R-defined suicidal behaviour (Tithi et al., 2025). The underlying data have since been released openly (Talukder, 2026).

Open data allow independent scrutiny, and three gaps motivate the present study. First, resampling methods such as ADASYN, when applied before the train/test split, leak synthetic neighbours of test cases into training and inflate performance; whether conclusions survive a leakage-free pipeline in this dataset is unknown. Second, clinical prediction models should be judged by calibration and net benefit as well as AUC (Collins et al., 2024; Vickers & Elkin, 2006), which earlier work on this cohort did not report. Third, with a single cohort and no second site, credible evidence about transportability must come from internal-external validation (Steyerberg & Harrell, 2016) and from clearly stated limits.

Our aims were to (1) establish a leakage-free benchmark for this dataset across model families and predictor sets; (2) quantify optimism, calibration and decision-analytic value; (3) assess transportability across institutions, residential areas, gender, relationship status, degree level and time since graduation; (4) test how much of the signal can be captured by a minimal item set; and (5) quantify how much resampling-before-splitting would have overstated performance.

# 2. Methods

## 2.1 Data source and participants

We used the public file "Unemployment data set.xlsx" (Zenodo record 19020347; CC BY 4.0), which contains 416 rows and 52 columns without missing values or duplicated rows. Data collection (convenience sampling, April–June 2024) and ethical approval (ERC/DP-2024/02) are described by the original authors (Tithi et al., 2025). Our work is a secondary analysis of fully anonymised public data and involved no new data collection. The Zenodo description states 150 participants, whereas the file contains 416 rows; we analysed all 416 and flag this discrepancy.

## 2.2 Instruments and outcome

Depression, anxiety and stress were taken from the 21-item DASS-21 (subscale sums multiplied by 2; Lovibond & Lovibond, 1995), insomnia from the 7-item ISI (Bastien et al., 2001) and suicidal behaviour from the four-item SBQ-R (Osman et al., 2001). We recomputed all totals from item responses; all stored totals matched. The primary outcome was SBQ-R total ≥ 8, a cut-off commonly used in clinical samples; it gave 111 positives (26.7%). The preprint text states a cut-off of 7 for the general population, but its count of 111 positives is reproduced only by ≥ 8, which we therefore used. A sensitivity analysis used ≥ 7 (136 positives). The outcome denotes a screen-positive status on a self-report questionnaire, not a clinical diagnosis or a prediction of future behaviour.

## 2.3 Predictors

Fourteen sociodemographic and employment variables (age, gender, residential area, family size, family environment, relationship status, log monthly family income, degree level, institution, years since graduation, part-time work, desired job, ever attempted a job test, currently unemployed and looking for a job) plus DASS depression, anxiety, stress and ISI totals (28 model parameters after dummy coding). The file has no codebook, so category codes are reported as stored and nominal variables with more than two levels were one-hot encoded. The "graduate job seeker or not" flag (369 vs 47) was not used as a predictor.

## 2.4 Models and validation

Four model families were compared: L2-penalised logistic regression, elastic-net logistic regression, random forest and XGBoost. Performance was estimated with repeated stratified 5-fold cross-validation (5 repeats; 25 outer folds). All data-dependent steps were fitted inside the training portion of each outer fold: standardisation, dummy coding, hyper-parameter selection (3-fold inner grid search minimising log-loss) and the decision thresholds. Two thresholds were derived from inner out-of-fold predictions: the one giving 80% sensitivity (a screening rule) and the Youden-optimal one. No resampling was used in the primary analysis. Predictor sets were: covariates only, clinical scales only (DASS-D, DASS-A, DASS-S, ISI), all predictors, ISI only, and ISI + DASS-anxiety.

Metrics were ROC-AUC with 95% bootstrap CI (1,000 resamples of repeat-averaged out-of-fold predictions), precision-recall AUC, Brier score, calibration slope and calibration-in-the-large (CITL), and sensitivity, specificity, PPV and NPV at the pre-specified thresholds. Models were compared by paired participant-level bootstrap (2,000 resamples). Net benefit was computed for threshold probabilities of 5–60% (Vickers & Elkin, 2006).

## 2.5 Optimism correction and sample size

We estimated optimism of the primary logistic model with 300 Harrell bootstrap resamples (regularisation fixed at the modal cross-validation choice, C = 0.1) and report optimism-corrected AUC and calibration slope. Adequacy of sample size was checked with criterion 1 of Riley et al. (2020) (target shrinkage 0.9).

## 2.6 Internal-external validation and transportability

For each cluster variable (institution, residential area, gender, relationship status, degree level) every cluster was held out in turn, and the logistic model was refitted without the splitting variable on the remaining participants (hyper-parameters tuned in the training part only) and evaluated on the held-out cluster, following Steyerberg and Harrell (2016). Clusters with fewer than 8 events or 8 non-events were not evaluated. We also evaluated two shifted-population tests: training on participants with up to the median years since graduation and testing on those with more years (and the reverse), and training on the 369 flagged job seekers and testing on the 47 others (the meaning of this flag is undocumented). These are internal analyses and are not a substitute for external validation in an independent sample.

## 2.7 Minimal screening set

To ask whether a short item set suffices, recursive feature elimination with logistic regression was applied to the 28 raw items (21 DASS-21 + 7 ISI) inside the 25 outer folds for k = 2, 3, 4, 5, 6, 8, 10, 14 and 28 retained items, with test-fold AUC averaged over folds. Selection frequencies were also recorded.

## 2.8 Leakage demonstration and interpretation

With fixed hyper-parameters we compared (a) no resampling, (b) ADASYN applied inside the training folds, and (c) ADASYN applied to the whole dataset before cross-validation. Interpretation used bootstrap odds ratios (500 resamples; numeric predictors standardised, so odds ratios are per SD) and held-out-fold permutation importance. Subgroup AUCs were computed from out-of-fold predictions. Additional sensitivity analyses used the ≥ 7 outcome and a ridge regression of the continuous SBQ-R score.

All analyses used Python (scikit-learn 1.9, XGBoost, imbalanced-learn, statsmodels); the random seed was 42.

# 3. Results

## 3.1 Cohort

Of 416 graduates, 111 (26.7%) screened positive. Screen-positive participants were older (median 26 vs 25 years), had been out of university longer (median 2 vs 1 years), were more often in the second gender category (43.2% vs 32.1%) and had markedly higher DASS and ISI scores (for example ISI median 18 vs 10; Table 1).

{{T1}}

## 3.2 Discrimination, calibration and model comparison

Performance in the repeated nested cross-validation is shown in Table 2 and Figures 1–2. With all predictors, logistic regression reached AUC 0.841 (95% CI 0.796–0.886), elastic-net 0.845, random forest 0.834 and XGBoost 0.833. Elastic-net was marginally better than logistic regression (ΔAUC +0.005, 95% CI 0.000 to 0.011), whereas random forest and XGBoost were not (ΔAUC −0.006, 95% CI −0.023 to 0.010; −0.006, −0.022 to 0.009). Sociodemographic variables alone gave AUC 0.707 and were clearly inferior to the full set (ΔAUC −0.131, 95% CI −0.181 to −0.082). Clinical scales alone gave 0.827, and adding the sociodemographic variables raised this by only 0.014 (95% CI −0.009 to 0.038 for the reverse comparison). ISI alone reached 0.780 and ISI plus DASS-anxiety 0.832, almost the full-model value.

{{T2}}

Calibration of the primary model was good (slope 1.02, CITL 0.01, Brier 0.132; Figure 3). Random forest tended to be under-confident (slope 1.23) and XGBoost slightly over-confident (0.93). The decision curve (Figure 4) showed net benefit above treat-all and treat-none across the whole 5–60% range for the full and ISI + anxiety models.

At the threshold giving 80% sensitivity in the training data, the full logistic model had specificity 0.74, PPV 0.53 and NPV 0.91 (Youden threshold: sensitivity 0.77, specificity 0.77). With 26.7% prevalence, about half of screen-positives at that cut would be true SBQ-R positives, and a negative result excludes positives about nine times in ten.

## 3.3 Optimism and sample size

The apparent AUC of the full logistic model was 0.875; the mean optimism was 0.026, giving an optimism-corrected AUC of 0.849 and a corrected calibration slope of 1.00 (apparent 1.20). Sample size was limited: 111 events for 28 candidate parameters gives 3.96 events per parameter, and Riley's criterion 1 (anticipated Cox–Snell R² 0.33, shrinkage 0.9) suggests about 616 participants. This is a limitation and is the reason we favoured penalised regression.

## 3.4 Internal-external validation and transportability

Held-out-cluster AUCs (Figure 7, Table 3) were between 0.79 and 0.93 (for example institution 1, n = 321: 0.834; institution 2, n = 65: 0.930; rural/urban areas: 0.877 and 0.807; gender groups: 0.824 each), compatible with the pooled estimate but with wide intervals in small clusters (institution 3: 0.842, 95% CI 0.636–0.964, 11 events). Calibration varied: slopes ranged from 0.60 to 2.11, and holding out degree level shifted CITL to −1.06 and +0.81 because degree level is strongly related to outcome prevalence (19% vs 46%). Discrimination therefore transported across these internal clusters, whereas absolute risk estimates did not.

In the shifted-population tests, training on shorter and testing on longer time since graduation gave AUC 0.880 (95% CI 0.823–0.934; slope 1.80), the reverse 0.782 (0.711–0.847; slope 0.75). Training on the 369 flagged job seekers and testing on the other 47 (7 events) gave 0.711 (95% CI 0.524–0.865), which is imprecise and cannot be interpreted beyond being consistent with moderate transport.

{{T3}}

## 3.5 Predictors

ISI and DASS-anxiety scores dominated (Figure 5): permutation importance was 0.061 AUC for ISI and 0.053 for anxiety, versus 0.009 or less for every other predictor. Adjusted odds ratios per SD were 1.86 (95% CI 1.43–2.50) for ISI and 1.73 (1.36–2.26) for DASS-anxiety; degree level 2 vs 1 was 1.39 (1.10–1.74). Because the category codes are undocumented, we make no substantive interpretation of the remaining sociodemographic coefficients. Stress and depression added little once anxiety and insomnia were in the model.

## 3.6 Minimal screening set

Item-level selection did not beat the subscale totals (Figure 6). Cross-validated AUC with 2, 5, 10 and all 28 items was 0.754, 0.789, 0.792 and 0.784. Items DASS 4, 8 and ISI 1, 2, 6 were the five retained on the full data; DASS 13, 18 and 19 were added at eight items. A 14-item combination of the ISI and DASS-anxiety subscales performed better (AUC 0.832) than any selected item subset, and a 7-item ISI alone reached 0.780. Item-level reduction therefore offers little advantage over the two short, validated scales.

## 3.7 Leakage demonstration and sensitivity analyses

Applying ADASYN to the whole dataset before cross-validation raised random-forest AUC to 0.906 (from 0.840 without resampling and 0.832 with ADASYN inside folds) after expanding the data from 416 to 604 rows, while logistic regression was unaffected (0.839, 0.826, 0.835). The gain for the flexible model is therefore an artefact of synthetic neighbours of test cases in the training set, and resampling did not improve honest performance in this dataset (Figure 8).

With the ≥ 7 cut-off (136 positives) AUC was 0.822 (95% CI 0.779–0.867) for logistic regression and 0.815 for XGBoost. Ridge regression on the continuous SBQ-R score gave an out-of-fold Spearman correlation of 0.55. Subgroup AUCs from out-of-fold predictions were similar for the two gender groups (0.848 and 0.827) and lower in the second residential area (0.793 vs 0.886).

# 4. Discussion

In a leakage-free, nested pipeline, SBQ-R-defined suicidal-behaviour screening status among Bangladeshi unemployed graduates was predicted with good discrimination (AUC about 0.84), good calibration and positive net benefit, and the gain from non-linear learners was nil. The most defensible message is therefore not that complex ML is needed but that two short self-report scales, insomnia and anxiety, carry nearly all of the available signal, which is concordant with literature linking sleep disturbance to suicidal behaviour. The sociodemographic variables that define the study population add little once those scales are known.

Our estimate is somewhat higher than the roughly 0.80 hold-out AUC reported in the preprint. A single 83-participant hold-out set is very noisy, so the two figures are compatible: in our repeated resampling of the same data, single 80/20 splits ranged from roughly 0.75 to 0.91 for logistic regression. We therefore recommend repeated nested validation with confidence intervals rather than a single split for datasets of this size.

The study adds three practical points for future work in resource-limited settings. First, discrimination travelled well across internal clusters but calibration did not; any deployment would need local recalibration of the intercept. Second, flexible learners combined with resampling before splitting can look much better than they are (0.84 to 0.91 here). Third, the 14-item ISI + DASS-anxiety combination is almost as informative as the full 18-variable model and could be a pragmatic candidate for further evaluation, which would have to be prospective.

## 4.1 Clinical implications

For clinicians and services working with unemployed young adults, the findings suggest that routine brief screening for sleep disturbance and anxiety is a more useful entry point than collecting many sociodemographic details, and that these symptoms are plausible targets for early intervention (for example, sleep-focused or anxiety-focused components of psychological treatment). The model is a screening aid at best: at an 80% sensitivity setting about half of the flagged graduates were SBQ-R positive, so flagged individuals require a structured clinical risk assessment. Cross-sectional associations do not show that treating insomnia or anxiety would reduce suicidal behaviour; that requires trial evidence.

## 4.2 Limitations

(1) **No true external validation.** All data come from one convenience sample collected in 2024; internal-external analyses assess heterogeneity within the sample only. Prospective validation in an independent sample, ideally from another region and with a clinical interview as reference, is required before any claim of generalisability. (2) **Self-report outcome and cross-sectional design.** SBQ-R captures lifetime and recent suicidal behaviour and was measured at the same time as the predictors, so the model identifies correlates, not future risk. (3) **Sample size.** 3.96 events per parameter is low; estimates have wide intervals. (4) **Convenience sampling and selection.** Participants who were willing to report may differ from other graduates. (5) **Documentation gaps.** The dataset has no codebook; category labels, the definition of the job-seeker flag and the dataset's relation to the preprint's analysis file are unclear (about a dozen variable counts differ by one to three rows from the preprint's Table 3, and the preprint's reported symptom prevalences could not be exactly reproduced). We did not attempt to reproduce the preprint and treat it as independent prior work. (6) **Cut-off dependence.** Results were similar at ≥ 7 but a different definition of the outcome may alter the findings. (7) **Ethics of use.** The models are research tools; they should not be used to make decisions about individuals.

# 5. Conclusions

In a transparent, leakage-free analysis of an open Bangladeshi dataset, a regularised logistic model using insomnia, anxiety and a few sociodemographic variables achieved cross-validated AUC 0.84 with good calibration; non-linear models and resampling added nothing real, and calibration, unlike discrimination, was not transportable across internal clusters. External, prospective validation in independent samples is the necessary next step.

# Declarations

**Ethics.** Secondary analysis of anonymised, publicly released data (CC BY 4.0). Original ethical approval: ERC/DP-2024/02, as reported by Tithi et al. (2025).

**Funding.** No specific funding was received for this work.

**Conflict of interest.** The author(s) declare no conflict of interest.

**Use of AI.** An AI assistant (Claude, Anthropic) was used to help write analysis code and draft the manuscript. The author(s) reviewed the analyses and take responsibility for the content.

**Data and code availability.** The data are openly available at Zenodo (10.5281/zenodo.19020347). Analysis code is available at [GitHub link].

# References

- Bastien CH, Vallières A, Morin CM. Validation of the Insomnia Severity Index as an outcome measure for insomnia research. Sleep Medicine. 2001.
- Chen T, Guestrin C. XGBoost: a scalable tree boosting system. KDD. 2016.
- Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024.
- He H, Bai Y, Garcia EA, Li S. ADASYN: adaptive synthetic sampling approach for imbalanced learning. IEEE IJCNN. 2008.
- Lovibond PF, Lovibond SH. The structure of negative emotional states: comparison of the DASS with the Beck Depression and Anxiety Inventories. Behaviour Research and Therapy. 1995.
- Osman A, Bagge CL, Gutierrez PM, et al. The Suicidal Behaviors Questionnaire-Revised (SBQ-R): validation with clinical and nonclinical samples. Assessment. 2001.
- Riley RD, et al. Calculating the sample size required for developing a clinical prediction model. BMJ. 2020.
- Steyerberg EW, Harrell FE. Prediction models need appropriate internal, internal-external, and external validation. Journal of Clinical Epidemiology. 2016.
- Talukder A. Unemployment data set (Zenodo, record 19020347). 2026. doi:10.5281/zenodo.19020347.
- Tithi, Talukder, Muyeed, Hossain, Labonya. Machine learning-based prediction of suicidal behavior among unemployed graduates in Bangladesh. Research Square preprint rs-8061644. 2025. doi:10.21203/rs.3.rs-8061644/v1.
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Medical Decision Making. 2006.
- Wolff RF, et al. PROBAST: a tool to assess the risk of bias and applicability of prediction model studies. Annals of Internal Medicine. 2019.

# Figures

![Figure 1. Cross-validated AUC by model and predictor set (repeated 5×5 nested CV; 95% bootstrap CI).](out/figs/fig1_auc_forest.png){width=85%}

![Figure 2. ROC curves of the full-predictor models and ISI-only logistic regression.](out/figs/fig2_roc.png){width=60%}

![Figure 3. Calibration of the primary logistic model (six risk groups, 95% CI).](out/figs/fig3_calibration.png){width=60%}

![Figure 4. Decision-curve analysis.](out/figs/fig4_decision_curve.png){width=70%}

![Figure 5. Adjusted odds ratios (left) and held-out permutation importance (right) for the primary logistic model.](out/figs/fig5_importance.png)

![Figure 6. Cross-validated AUC of item subsets selected by RFE inside folds, with subscale benchmarks.](out/figs/fig6_screener.png){width=70%}

![Figure 7. Internal-external validation: AUC in each held-out cluster (dotted line: optimism-corrected AUC).](out/figs/fig7_internal_external.png){width=85%}

![Figure 8. Effect of ADASYN applied before versus inside cross-validation.](out/figs/fig8_leakage.png){width=65%}
