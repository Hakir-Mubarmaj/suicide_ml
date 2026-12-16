"""Stage 2: optimism-corrected bootstrap, internal-external (leave-one-group-out)
validation, transportability tests, subgroup performance, sensitivity analyses,
and sample-size (Riley) check. Primary model = tuned L2 logistic regression, Full set."""
import json
from common import *

d = load(); y = d.y.values
res = {}

# ---------- tuned primary-model helper ----------
def fit_lr(Xtr, ytr, cols=FULL, seed=SEED):
    pipe, grid = get_model("LR", cols, seed)
    gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", n_jobs=1,
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    return gs.fit(Xtr[cols], ytr)

def boot_ci(yt, p, B=1000, seed=SEED):
    rng = np.random.default_rng(seed); a = []
    for _ in range(B):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() != yt[i].max():
            a.append(roc_auc_score(yt[i], p[i]))
    return [float(v) for v in np.percentile(a, [2.5, 97.5])]

# ---------- 1. Harrell optimism bootstrap (fixed C = modal CV choice) ----------
s1 = loadp("s1_results.pkl") if os.path.exists(os.path.join(OUT, "s1_results.pkl")) else None
Cs = [p["clf__C"] for p in s1[("LR", "Full")]["params"]] if s1 else [0.1]
C_mod = max(set(Cs), key=Cs.count)
def lr_fixed(C):
    pipe, _ = get_model("LR", FULL); pipe.set_params(clf__C=C); return pipe
app = lr_fixed(C_mod).fit(d[FULL], y)
pa = app.predict_proba(d[FULL])[:, 1]
auc_app, (sl_app, _) = roc_auc_score(y, pa), calib(pa, y)
rng = np.random.default_rng(SEED); opt_auc, opt_sl, B = [], [], 300
def one(b):
    r = np.random.default_rng(SEED + b); i = r.integers(0, len(y), len(y))
    m = lr_fixed(C_mod).fit(d.iloc[i][FULL], y[i])
    pb = m.predict_proba(d.iloc[i][FULL])[:, 1]; po = m.predict_proba(d[FULL])[:, 1]
    return (roc_auc_score(y[i], pb) - roc_auc_score(y, po), calib(pb, y[i])[0] - calib(po, y)[0])
o = np.array(Parallel(n_jobs=NJOBS)(delayed(one)(b) for b in range(B)))
res["optimism"] = dict(C=C_mod, auc_apparent=auc_app, auc_corrected=float(auc_app - o[:, 0].mean()),
                       optimism_auc=float(o[:, 0].mean()), slope_apparent=sl_app,
                       slope_corrected=float(sl_app - o[:, 1].mean()), B=B)
print("optimism", res["optimism"], flush=True)

# ---------- 2. Internal-external (leave-one-cluster-out) validation ----------
def iecv(groupcol, labels=None, min_pos=8, min_neg=8):
    rows = []
    for g in sorted(d[groupcol].unique()):
        te = (d[groupcol] == g).values; tr = ~te
        if y[te].sum() < min_pos or (1 - y[te]).sum() < min_neg:
            rows.append(dict(group=str(g), n=int(te.sum()), pos=int(y[te].sum()), skipped=True)); continue
        cols = [c for c in FULL if c != groupcol]   # splitting variable is removed from the model
        gs = fit_lr(d[tr], y[tr], cols); p = gs.predict_proba(d[te][cols])[:, 1]
        sl, ci = calib(p, y[te])
        lo, hi = boot_ci(y[te], p)
        rows.append(dict(group=str(g), n=int(te.sum()), pos=int(y[te].sum()), auc=float(roc_auc_score(y[te], p)),
                         auc_lo=lo, auc_hi=hi, slope=sl, citl=ci, brier=float(brier_score_loss(y[te], p)),
                         skipped=False))
    return rows
res["iecv"] = {c: iecv(c) for c in ["graduatinginstitution", "Residentialarea", "Gender",
                                     "Relationshipstatus", "Themostrecentdegreeattained"]}
# pseudo-temporal: train on recent graduates, test on those graduated longer ago (and reverse)
med = d["yearspassedaftergraduation"].median()
for tag, te in (("train<=median -> test>median", (d.yearspassedaftergraduation > med).values),
                ("train>median -> test<=median", (d.yearspassedaftergraduation <= med).values)):
    tr = ~te; gs = fit_lr(d[tr], y[tr]); p = gs.predict_proba(d[te][FULL])[:, 1]
    sl, ci = calib(p, y[te]); lo, hi = boot_ci(y[te], p)
    res.setdefault("shift", []).append(dict(test=tag, n=int(te.sum()), pos=int(y[te].sum()),
        auc=float(roc_auc_score(y[te], p)), auc_lo=lo, auc_hi=hi, slope=sl, citl=ci))
# transport to the 47 participants flagged agraduatejobseekerornot==2 (definition not documented)
te = (d.agraduatejobseekerornot == 2).values; tr = ~te
gs = fit_lr(d[tr], y[tr]); p = gs.predict_proba(d[te][FULL])[:, 1]
lo, hi = boot_ci(y[te], p)
res["flag2"] = dict(n=int(te.sum()), pos=int(y[te].sum()), auc=float(roc_auc_score(y[te], p)),
                    auc_lo=lo, auc_hi=hi, **dict(zip(("slope", "citl"), calib(p, y[te]))))
print("iecv/shift/flag2 done", flush=True)

# ---------- 3. Subgroup AUC from primary-model nested-CV predictions ----------
if s1:
    pm = s1[("LR", "Full")]["P"].mean(0)
    sub = {}
    for c in ["Gender", "Residentialarea", "graduatinginstitution", "Themostrecentdegreeattained"]:
        sub[c] = []
        for g in sorted(d[c].unique()):
            m = (d[c] == g).values
            if y[m].min() != y[m].max() and y[m].sum() >= 5:
                sub[c].append(dict(group=str(g), n=int(m.sum()), pos=int(y[m].sum()),
                                   auc=float(roc_auc_score(y[m], pm[m])), ci=boot_ci(y[m], pm[m])))
    res["subgroups"] = sub

# ---------- 4. Sensitivity: SBQ-R >= 7, and continuous SBQ-R ----------
d7 = d.copy(); y7 = (d7.SBQ >= 7).astype(int).values
r7 = {m: summarize(nested_cv(d7, m, "Full", n_repeats=3, y=y7)) for m in ("LR", "XGB")}
res["cut7"] = dict(pos=int(y7.sum()), **{m: {k: r7[m][k] for k in ("auc", "auc_ci_lo", "auc_ci_hi", "slope")} for m in r7})
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr
oof = np.zeros(len(d)); sp = []
for rep in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(d, y):
        m = Pipeline([("pre", make_pre(FULL)), ("r", RidgeCV(alphas=np.logspace(-1, 3, 20)))]).fit(d.iloc[tr][FULL], d.SBQ.values[tr])
        oof[te] = m.predict(d.iloc[te][FULL])
    sp.append(spearmanr(oof, d.SBQ).correlation)
res["continuous"] = dict(spearman_mean=float(np.mean(sp)))

# ---------- 5. Sample size adequacy (Riley et al. 2020, criterion 1) ----------
n, ev = len(d), int(y.sum()); phi = ev / n
lnL0 = n * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi))
max_r2cs = 1 - np.exp(2 * lnL0 / n)
npar = make_pre(FULL).fit(d[FULL]).transform(d[FULL][:5]).shape[1]
from sklearn.metrics import log_loss
ll1 = -log_loss(y, pa, normalize=False)
r2cs = 1 - np.exp(-2 * (ll1 - lnL0) / n)
S = 0.9; r2 = float(r2cs)
n_req = npar / ((S - 1) * np.log(1 - r2 / S))
res["sample_size"] = dict(n=n, events=ev, candidate_params=int(npar), epv=float(ev / npar),
                          r2cs_apparent=r2, max_r2cs=float(max_r2cs), n_required_shrink09=float(n_req))
print(res["sample_size"], flush=True)
json.dump(res, open(os.path.join(OUT, "s2_validation.json"), "w"), indent=1, default=float)
print("done")
