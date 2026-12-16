"""Stage 4: manuscript tables (CSV) and figures (PNG, 300 dpi)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from common import *

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"})
C = {"LR": "#0072B2", "ENet": "#009E73", "RF": "#E69F00", "XGB": "#D55E00", "g": "#6b6b6b"}
d = load(); y = d.y.values
s1 = loadp("s1_results.pkl"); S1 = json.load(open(f"{OUT}/s1_summary.json"))
S2 = json.load(open(f"{OUT}/s2_validation.json")); S3 = json.load(open(f"{OUT}/s3_extras.json"))
pm = lambda k: s1[k]["P"].mean(0)
LAB = {"LR": "Logistic regression", "ENet": "Elastic-net LR", "RF": "Random forest", "XGB": "XGBoost"}

# ---------------- Table 1: descriptives by outcome ----------------
rows = []
for c in NUM[:2] + ["yearspassedaftergraduation"] + CLIN + ["SBQ"]:
    a, b = d.loc[y == 1, c], d.loc[y == 0, c]
    rows.append(dict(variable=c, positive=f"{a.median():.0f} [{a.quantile(.25):.0f}-{a.quantile(.75):.0f}]",
                     negative=f"{b.median():.0f} [{b.quantile(.25):.0f}-{b.quantile(.75):.0f}]",
                     p=stats.mannwhitneyu(a, b).pvalue))
for c in BIN + CAT:
    ct = pd.crosstab(d[c], y)
    p = stats.chi2_contingency(ct)[1]
    for lv in ct.index:
        rows.append(dict(variable=f"{c} = {lv}", positive=f"{ct.loc[lv, 1]} ({100*ct.loc[lv,1]/ct[1].sum():.1f}%)",
                         negative=f"{ct.loc[lv, 0]} ({100*ct.loc[lv,0]/ct[0].sum():.1f}%)", p=p if lv == ct.index[0] else np.nan))
t1 = pd.DataFrame(rows); t1["p"] = t1["p"].round(4)
t1.to_csv(f"{OUT}/table1_descriptives.csv", index=False)

# ---------------- Table 2/3: performance ----------------
r2 = []
for k, v in S1.items():
    m, f = k.split("|")
    r2.append(dict(model=m, features=f, AUC=f"{v['auc']:.3f}", AUC_95CI=f"{v['auc_ci_lo']:.3f}-{v['auc_ci_hi']:.3f}",
                   fold_AUC_mean_sd=f"{v['fold_auc_mean']:.3f} ({v['fold_auc_sd']:.3f})", PR_AUC=f"{v['prauc']:.3f}",
                   Brier=f"{v['brier']:.3f}", calib_slope=f"{v['slope']:.2f}", CITL=f"{v['citl']:.2f}",
                   sens_at_80=f"{v['sens_t80']:.2f}", spec_at_80=f"{v['spec_t80']:.2f}", PPV_80=f"{v['ppv_t80']:.2f}", NPV_80=f"{v['npv_t80']:.2f}",
                   sens_youden=f"{v['sens_youden']:.2f}", spec_youden=f"{v['spec_youden']:.2f}"))
pd.DataFrame(r2).to_csv(f"{OUT}/table2_performance.csv", index=False)
rows = []
for c, lst in S2["iecv"].items():
    for x in lst:
        if not x.get("skipped"):
            rows.append(dict(split_by=c, held_out=x["group"], n=x["n"], events=x["pos"], AUC=round(x["auc"], 3),
                             CI=f"{x['auc_lo']:.3f}-{x['auc_hi']:.3f}", cal_slope=round(x["slope"], 2), CITL=round(x["citl"], 2)))
for x in S2["shift"]:
    rows.append(dict(split_by="graduation-time shift", held_out=x["test"], n=x["n"], events=x["pos"], AUC=round(x["auc"], 3),
                     CI=f"{x['auc_lo']:.3f}-{x['auc_hi']:.3f}", cal_slope=round(x["slope"], 2), CITL=round(x["citl"], 2)))
f2 = S2["flag2"]
rows.append(dict(split_by="job-seeker flag", held_out="flag=2 (undocumented)", n=f2["n"], events=f2["pos"], AUC=round(f2["auc"], 3),
                 CI=f"{f2['auc_lo']:.3f}-{f2['auc_hi']:.3f}", cal_slope=round(f2["slope"], 2), CITL=round(f2["citl"], 2)))
pd.DataFrame(rows).to_csv(f"{OUT}/table3_internal_external_validation.csv", index=False)

# ---------------- Fig 1: AUC forest ----------------
order = [("LR", "Covariates"), ("XGB", "Covariates"), ("LR", "ISI only"), ("LR", "ISI + Anxiety"),
         ("LR", "Clinical scales"), ("RF", "Clinical scales"), ("XGB", "Clinical scales"),
         ("LR", "Full"), ("ENet", "Full"), ("RF", "Full"), ("XGB", "Full")]
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for i, (m, f) in enumerate(order[::-1]):
    v = S1[f"{m}|{f}"]
    ax.errorbar(v["auc"], i, xerr=[[v["auc"] - v["auc_ci_lo"]], [v["auc_ci_hi"] - v["auc"]]], fmt="o", color=C[m], capsize=3)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{LAB[m]} - {f}" for m, f in order[::-1]])
ax.axvline(0.5, color="#bbb", lw=.8, ls=":"); ax.set_xlim(0.55, 0.95); ax.set_xlabel("Cross-validated ROC-AUC (95% bootstrap CI)")
fig.savefig(f"{FIG}/fig1_auc_forest.png"); plt.close()

# ---------------- Fig 2: ROC ----------------
fig, ax = plt.subplots(figsize=(4.4, 4.2))
for m in ("LR", "ENet", "RF", "XGB"):
    fpr, tpr, _ = roc_curve(y, pm((m, "Full"))); ax.plot(fpr, tpr, color=C[m], label=f"{LAB[m]} ({S1[f'{m}|Full']['auc']:.2f})")
fpr, tpr, _ = roc_curve(y, pm(("LR", "ISI only"))); ax.plot(fpr, tpr, color=C["g"], ls="--", label=f"ISI only LR ({S1['LR|ISI only']['auc']:.2f})")
ax.plot([0, 1], [0, 1], color="#ccc", lw=.8); ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.legend(frameon=False, fontsize=11, loc="lower right")
fig.savefig(f"{FIG}/fig2_roc.png"); plt.close()

# ---------------- Fig 3: calibration (LR Full) ----------------
p = pm(("LR", "Full")); q = pd.qcut(p, 6, duplicates="drop")
g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
se = np.sqrt(g.y * (1 - g.y) / g.n)
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.plot([0, 1], [0, 1], color="#bbb", ls="--"); ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt="o-", color=C["LR"], capsize=3)
v = S1["LR|Full"]; ax.text(.03, .9, f"slope {v['slope']:.2f}\nCITL {v['citl']:.2f}\nBrier {v['brier']:.3f}", transform=ax.transAxes)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion")
fig.savefig(f"{FIG}/fig3_calibration.png"); plt.close()

# ---------------- Fig 4: decision curve ----------------
th = np.linspace(0.05, 0.6, 56); n = len(y); prev = y.mean()
def nb(pred, t):
    b = pred >= t; return (np.sum(b & (y == 1)) - np.sum(b & (y == 0)) * t / (1 - t)) / n
fig, ax = plt.subplots(figsize=(6, 4.4))
ax.plot(th, [prev - (1 - prev) * t / (1 - t) for t in th], color="#999", label="Treat all")
ax.axhline(0, color="k", lw=.8, label="Treat none")
for key, col, lab in ((("LR", "Full"), C["LR"], "LR full"), (("LR", "ISI + Anxiety"), C["RF"], "LR ISI + Anxiety"), (("LR", "ISI only"), C["g"], "LR ISI only")):
    ax.plot(th, [nb(pm(key), t) for t in th], color=col, label=lab)
ax.set_ylim(-0.05, 0.3); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit"); ax.legend(frameon=False, fontsize=11)
fig.savefig(f"{FIG}/fig4_decision_curve.png"); plt.close()

# ---------------- Fig 5: odds ratios + permutation importance ----------------
orr = pd.DataFrame(S3["odds_ratios"]); orr = orr[orr.feature.isin(NUM + BIN + CLIN) | orr.lo.gt(1) | orr.hi.lt(1)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.75})
SH = {"Themostrecentdegreeattained": "Degree level", "currentlyunemployedandlookingforajob": "Unemployed, seeking job", "yearspassedaftergraduation": "Years since graduation", "involvedinanyparttimework_3": "Part-time work (level 3)", "Desirablejob_4": "Desired job (level 4)", "Relationshipstatus_4": "Relationship (level 4)", "everattemptajobtest": "Ever attempted job test", "Residentialarea": "Residence", "Familysize": "Family size", "involvedinanyparttimework": "Part-time work", "Desirablejob": "Desired job", "familyenvironmentfriendly": "Family environment", "Relationshipstatus": "Relationship status", "graduatinginstitution": "Institution", "Age": "Age", "log_income": "Log income", "DEP": "DASS depression", "ANX": "DASS anxiety", "STR": "DASS stress", "ISI": "Insomnia (ISI)"}
orr["feature"] = orr.feature.map(lambda v: SH.get(v, v)); orr = orr.iloc[::-1]
a1.errorbar(orr.OR, range(len(orr)), xerr=[orr.OR - orr.lo, orr.hi - orr.OR], fmt="o", color=C["LR"], capsize=2)
a1.axvline(1, color="#999", ls=":"); a1.set_yticks(range(len(orr))); a1.set_yticklabels(orr.feature); a1.set_xscale("log")
a1.set_xlabel("Adjusted odds ratio per 1 SD / vs reference (95% bootstrap CI)")
pi = pd.Series({k: v["mean"] for k, v in S3["perm_importance_LR"].items()}).sort_values()[-8:]
a2.barh([SH.get(v, v) for v in pi.index], pi.values, color=C["LR"]); a2.set_xlabel("Drop in AUC when permuted")
fig.savefig(f"{FIG}/fig5_importance.png"); plt.close()

# ---------------- Fig 6: screener ----------------
sc = S3["screener"]["auc_by_k"]; ks = sorted(int(k) for k in sc)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.errorbar(ks, [sc[str(k)]["auc"] for k in ks], yerr=[sc[str(k)]["sd"] / np.sqrt(25) for k in ks], fmt="o-", color=C["LR"], capsize=3, label="Item subset (RFE inside CV)")
ax.axhline(S1["LR|ISI + Anxiety"]["auc"], color=C["RF"], ls="--", label="ISI + DASS-anxiety subscales (14 items)")
ax.axhline(S1["LR|ISI only"]["auc"], color=C["g"], ls=":", label="ISI total (7 items)")
ax.set_xlabel("Number of questionnaire items retained"); ax.set_ylabel("Cross-validated AUC"); ax.legend(frameon=False, fontsize=10, loc="lower right")
fig.savefig(f"{FIG}/fig6_screener.png"); plt.close()

# ---------------- Fig 7: internal-external validation ----------------
items = [(f"{c.replace('graduatinginstitution','Institution').replace('Residentialarea','Residence').replace('Relationshipstatus','Relationship').replace('Themostrecentdegreeattained','Degree')} = {x['group']} (n={x['n']}, e={x['pos']})", x)
         for c, l in S2["iecv"].items() for x in l if not x.get("skipped")]
fig, ax = plt.subplots(figsize=(8, 5.6))
for i, (lab, x) in enumerate(items[::-1]):
    ax.errorbar(x["auc"], i, xerr=[[x["auc"] - x["auc_lo"]], [x["auc_hi"] - x["auc"]]], fmt="o", color=C["LR"], capsize=3)
ax.set_yticks(range(len(items))); ax.set_yticklabels([l for l, _ in items[::-1]], fontsize=11)
ax.axvline(S2["optimism"]["auc_corrected"], color=C["g"], ls=":"); ax.set_xlim(0.45, 1.02)
ax.set_xlabel("AUC in held-out cluster (model trained on remaining clusters)")
fig.savefig(f"{FIG}/fig7_internal_external.png"); plt.close()

# ---------------- Fig 8: leakage demo ----------------
lk = S3["leakage"]; fig, ax = plt.subplots(figsize=(5.6, 4.2)); w = .26
for j, (k, lab, col) in enumerate((("no_resampling", "No resampling", C["g"]), ("adasyn_inside_folds", "ADASYN inside folds", C["LR"]),
                                   ("adasyn_before_split_LEAKY", "ADASYN before split (leaky)", C["RF"]))):
    ax.bar(np.arange(2) + (j - 1) * w, [lk[m][k][0] for m in ("LR", "RF")], w, yerr=[lk[m][k][1] / 5 for m in ("LR", "RF")], color=col, label=lab, capsize=2)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Logistic regression", "Random forest"]); ax.set_ylim(0.7, 0.95); ax.set_ylabel("Cross-validated AUC")
ax.legend(frameon=False, fontsize=11, loc="upper left")
fig.savefig(f"{FIG}/fig8_leakage.png"); plt.close()
print(sorted(os.listdir(FIG)), sorted(f for f in os.listdir(OUT) if f.endswith(".csv")))
