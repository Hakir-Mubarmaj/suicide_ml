# Leakage-free ML for SBQ-R screening among Bangladeshi unemployed graduates

Data: Zenodo 10.5281/zenodo.19020347 (CC BY 4.0). Place `Unemployment_data_set.xlsx` in this folder.

    pip install scikit-learn xgboost imbalanced-learn statsmodels matplotlib scipy pandas openpyxl joblib tabulate
    python s1_main.py          # repeated nested CV, 14 model x feature-set runs (~6 min on 2 CPUs)
    python s2_validation.py    # optimism bootstrap, internal-external validation, sensitivity, sample size
    python s3_extras.py        # leakage demo, item screener, paired comparisons, odds ratios, permutation importance
    python s4_figures_tables.py

Env vars: DATA_XLSX (path), SBQ_CUTOFF (default 8), REPEATS, NJOBS. Seed 42.
Research use only; not an individual risk-assessment tool.
