"""Stage 3: leakage demonstration, ultra-short item screener, paired model comparison,
interpretability (odds ratios with bootstrap CI + CV permutation importance)."""
import json
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as IPipe
from sklearn.feature_selection import RFE
from common import *

d = load(); y = d.y.values
s1 = loadp("s1_results.pkl")
res = {}
rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
splits = list(rs.split(d, y))

def cv_auc(make, X, y_):
    def one(tr, te):
        m = make().fit(X[tr] if isinstance(X, np.ndarray) else X.iloc[tr], y_[tr])
        Xt = X[te] if isinstance(X, np.ndarray) else X.iloc[te]
        return roc_auc_score(y_[te], m.predict_proba(Xt)[:, 1])
    a = Parallel(n_jobs=NJOBS)(delayed(one)(tr, te) for tr, te in splits)
    return float(np.mean(a)), float(np.std(a, ddof=1))

# ---------- 1. Leakage demonstration (fixed hyper-parameters, Full set) ----------
mk = {"LR": lambda: LogisticRegression(C=0.3, max_iter=5000),
      "RF": lambda: RandomForestClassifier(300, max_depth=5, min_samples_leaf=3, random_state=SEED, n_jobs=1)}
leak = {}
for nm, f in mk.items():
    proper = lambda f=f: IPipe([("pre", make_pre(FULL)), ("ada", ADASYN(random_state=SEED)), ("clf", f())])
    plain = lambda f=f: Pipeline([("pre", make_pre(FULL)), ("clf", f())])
    Xp = make_pre(FULL).fit_transform(d[FULL])
    Xr, yr = ADASYN(random_state=SEED).fit_resample(Xp, y)           # LEAKY: resample before split
    rs_leak = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(Xr, yr))
    la = Parallel(n_jobs=NJOBS)(delayed(lambda tr, te: roc_auc_score(
        yr[te], f().fit(Xr[tr], yr[tr]).predict_proba(Xr[te])[:, 1]))(tr, te) for tr, te in rs_leak)
    leak[nm] = dict(no_resampling=cv_auc(plain, d[FULL], y), adasyn_inside_folds=cv_auc(proper, d[FULL], y),
                    adasyn_before_split_LEAKY=(float(np.mean(la)), float(np.std(la, ddof=1))), n_after_adasyn=int(len(yr)))
res["leakage"] = leak
print("leakage", leak, flush=True)

# ---------- 2. Ultra-short screener: RFE over the 28 raw items, inside CV ----------
Xi = d[ITEMS].values.astype(float)
ks = [2, 3, 4, 5, 6, 8, 10, 14, 28]
def scr(tr, te):
    out, sel = {}, {}
    sc = StandardScaler().fit(Xi[tr]); A, B = sc.transform(Xi[tr]), sc.transform(Xi[te])
    for k in ks:
        r = RFE(LogisticRegression(C=0.3, max_iter=3000), n_features_to_select=k).fit(A, y[tr])
        m = LogisticRegression(C=1.0, max_iter=3000).fit(A[:, r.support_], y[tr])
        out[k] = roc_auc_score(y[te], m.predict_proba(B[:, r.support_])[:, 1]); sel[k] = r.support_.astype(int)
    return out, sel
rr = Parallel(n_jobs=NJOBS)(delayed(scr)(tr, te) for tr, te in splits)
screener = {str(k): dict(auc=float(np.mean([o[0][k] for o in rr])), sd=float(np.std([o[0][k] for o in rr], ddof=1))) for k in ks}
freq = {k: {ITEMS[j]: float(np.mean([o[1][k][j] for o in rr])) for j in range(len(ITEMS))} for k in (5, 8)}
sc = StandardScaler().fit(Xi)
final = {}
for k in (5, 8):
    r = RFE(LogisticRegression(C=0.3, max_iter=3000), n_features_to_select=k).fit(sc.transform(Xi), y)
    final[k] = [ITEMS[j] for j in np.where(r.support_)[0]]
res["screener"] = dict(auc_by_k=screener, selection_freq=freq, final_items_full_data=final)
# sum-score baselines (no learning): ISI total, and ISI+Anx subscale sum
res["baseline_sumscores"] = {c: float(roc_auc_score(y, d[c])) for c in ["ISI", "ANX", "DEP", "STR"]}
print("screener", screener, flush=True)

# ---------- 3. Paired model comparison (bootstrap over participants, repeat-averaged OOF) ----------
def pm(k): return s1[k]["P"].mean(0)
def dauc(a, b, B=2000):
    rng = np.random.default_rng(SEED); pa, pb = pm(a), pm(b); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return dict(diff=float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
ref = ("LR", "Full")
res["paired"] = {f"{a[0]}|{a[1]} vs LR|Full": dauc(a, ref) for a in
                 [("ENet", "Full"), ("RF", "Full"), ("XGB", "Full"), ("LR", "Clinical scales"), ("LR", "Covariates"), ("LR", "ISI only")]}

# ---------- 4. Interpretability ----------
Cs = [p["clf__C"] for p in s1[("LR", "Full")]["params"]]; C = max(set(Cs), key=Cs.count)
pipe, _ = get_model("LR", FULL); pipe.set_params(clf__C=C)
names = None
def bs(b):
    r = np.random.default_rng(SEED + b); i = r.integers(0, len(y), len(y))
    m = clone(pipe).fit(d.iloc[i][FULL], y[i])
    return dict(zip(m.named_steps["pre"].get_feature_names_out(), m.named_steps["clf"].coef_[0]))
m0 = clone(pipe).fit(d[FULL], y)
names = list(m0.named_steps["pre"].get_feature_names_out())
_b = Parallel(n_jobs=NJOBS)(delayed(bs)(b) for b in range(500))
B = np.array([[r.get(n, np.nan) for n in names] for r in _b])
co = m0.named_steps["clf"].coef_[0]
res["odds_ratios"] = [dict(feature=n.replace("num__", "").replace("cat__", ""), OR=float(np.exp(c)),
                           lo=float(np.exp(np.nanpercentile(B[:, j], 2.5))), hi=float(np.exp(np.nanpercentile(B[:, j], 97.5))))
                      for j, (n, c) in enumerate(zip(names, co))]
# permutation importance on held-out folds (drop in AUC, grouped by original column)
def perm(tr, te, model="LR"):
    m = clone(pipe).fit(d.iloc[tr][FULL], y[tr]); base = roc_auc_score(y[te], m.predict_proba(d.iloc[te][FULL])[:, 1])
    rng = np.random.default_rng(0); out = {}
    for c in FULL:
        dd = []
        for _ in range(10):
            X = d.iloc[te][FULL].copy(); X[c] = rng.permutation(X[c].values)
            dd.append(base - roc_auc_score(y[te], m.predict_proba(X)[:, 1]))
        out[c] = np.mean(dd)
    return out
pr = Parallel(n_jobs=NJOBS)(delayed(perm)(tr, te) for tr, te in splits[:10])
res["perm_importance_LR"] = {c: dict(mean=float(np.mean([p[c] for p in pr])), sd=float(np.std([p[c] for p in pr], ddof=1))) for c in FULL}
json.dump(res, open(os.path.join(OUT, "s3_extras.json"), "w"), indent=1, default=float)
print("done")
