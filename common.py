"""Shared utilities: data loading, feature sets, models, nested CV, metrics.

Dataset: Zenodo 10.5281/zenodo.19020347 (CC BY 4.0), 416 Bangladeshi graduates.
Outcome (primary): SBQ-R total >= 8 (suicidal-behaviour screen positive).
Everything that learns anything (scaling, encoding, tuning, thresholds) happens
INSIDE the training folds -> no leakage.
"""
import os, warnings, pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import statsmodels.api as sm

warnings.filterwarnings("ignore")

DATA = os.environ.get("DATA_XLSX", "Unemployment_data_set.xlsx")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)
SEED = 42
NJOBS = int(os.environ.get("NJOBS", os.cpu_count() or 1))
CUTOFF = int(os.environ.get("SBQ_CUTOFF", 8))

NUM = ["Age", "Familysize", "log_income", "yearspassedaftergraduation"]
BIN = ["Gender", "Residentialarea", "Themostrecentdegreeattained",
       "everattemptajobtest", "currentlyunemployedandlookingforajob"]
CAT = ["familyenvironmentfriendly", "Relationshipstatus",
       "graduatinginstitution", "involvedinanyparttimework", "Desirablejob"]
COV = NUM + BIN + CAT                       # 14 sociodemographic covariates
CLIN = ["DEP", "ANX", "STR", "ISI"]         # DASS-21 subscales (x2) + ISI
FULL = COV + CLIN
FEATSETS = {"Covariates": COV, "Clinical scales": CLIN, "Full": FULL,
            "ISI only": ["ISI"], "ISI + Anxiety": ["ISI", "ANX"]}
ITEMS = [f"DASS{i}" for i in range(1, 22)] + [f"ISI{i}" for i in range(1, 8)]


def load():
    d = pd.read_excel(DATA)
    d = d.rename(columns={f"SQB{i}": f"SBQ{i}" for i in range(1, 5)})
    sc = lambda idx: 2 * d[[f"DASS{i}" for i in idx]].sum(axis=1)
    d["DEP"] = sc([3, 5, 10, 13, 16, 17, 21])
    d["ANX"] = sc([2, 4, 7, 9, 15, 19, 20])
    d["STR"] = sc([1, 6, 8, 11, 12, 14, 18])
    d["ISI"] = d[[f"ISI{i}" for i in range(1, 8)]].sum(axis=1)
    d["SBQ"] = d[[f"SBQ{i}" for i in range(1, 5)]].sum(axis=1)
    d["log_income"] = np.log1p(d["familymonthlyincome"])
    d["y"] = (d["SBQ"] >= CUTOFF).astype(int)
    return d.reset_index(drop=True)


def make_pre(cols):
    num = [c for c in cols if c not in CAT]
    cat = [c for c in cols if c in CAT]
    tr = [("num", StandardScaler(), num)]
    if cat:
        tr.append(("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                                        sparse_output=False), cat))
    return ColumnTransformer(tr)


def get_model(name, cols, seed=SEED):
    pre = make_pre(cols)
    if name == "LR":
        clf = LogisticRegression(max_iter=5000)
        grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}
    elif name == "ENet":
        clf = LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=8000)
        grid = {"clf__C": [0.1, 0.3, 1], "clf__l1_ratio": [0.2, 0.6, 0.9]}
    elif name == "RF":
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
        grid = {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [3, 8]}
    elif name == "XGB":
        clf = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", n_jobs=1, verbosity=0,
                            random_state=seed)
        grid = {"clf__max_depth": [2, 3], "clf__n_estimators": [100, 250]}
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)]), grid


def _thresholds(p_in, y_in):
    fpr, tpr, thr = roc_curve(y_in, p_in)
    i80 = int(np.argmax(tpr >= 0.80))
    return float(thr[i80]), float(thr[int(np.argmax(tpr - fpr))])


def _fold(name, cols, X, y, tr, te, seed):
    pipe, grid = get_model(name, cols, seed)
    gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", n_jobs=1,
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    gs.fit(X.iloc[tr][cols], y[tr])
    p = gs.predict_proba(X.iloc[te][cols])[:, 1]
    inner = cross_val_predict(clone(gs.best_estimator_), X.iloc[tr][cols], y[tr],
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    t80, ty = _thresholds(inner, y[tr])
    return dict(te=te, p=p, params=gs.best_params_, t80=t80, ty=ty)


def nested_cv(d, name, featset, n_splits=5, n_repeats=5, seed=SEED, y=None):
    """Repeated nested CV. Returns dict with per-repeat OOF predictions."""
    cols = FEATSETS[featset] if isinstance(featset, str) else featset
    y = d["y"].values if y is None else y
    rs = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(rs.split(d, y))
    out = Parallel(n_jobs=NJOBS)(delayed(_fold)(name, cols, d, y, tr, te, seed + i)
                                 for i, (tr, te) in enumerate(splits))
    P = np.zeros((n_repeats, len(d)))
    conf = np.zeros((n_repeats, 2, 4))  # [thr80, youden] x (tp, fn, fp, tn)
    fold_auc = []
    for i, ((tr, te), o) in enumerate(zip(splits, out)):
        r = i // n_splits
        P[r, te] = o["p"]
        fold_auc.append(roc_auc_score(y[te], o["p"]))
        for k, t in enumerate((o["t80"], o["ty"])):
            pred = o["p"] >= t
            yy = y[te]
            conf[r, k] += [np.sum(pred & (yy == 1)), np.sum(~pred & (yy == 1)),
                           np.sum(pred & (yy == 0)), np.sum(~pred & (yy == 0))]
    return dict(P=P, conf=conf, fold_auc=np.array(fold_auc), y=y,
                params=[o["params"] for o in out], name=name, featset=str(featset))


def calib(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    lp = np.log(p / (1 - p))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                  offset=lp).fit().params[0]
    return float(slope), float(citl)


def summarize(res):
    P, y, conf = res["P"], res["y"], res["conf"]
    R = P.shape[0]
    rows = [dict(auc=roc_auc_score(y, P[r]), prauc=average_precision_score(y, P[r]),
                 brier=brier_score_loss(y, P[r]), **dict(zip(("slope", "citl"), calib(P[r], y))))
            for r in range(R)]
    df = pd.DataFrame(rows)
    s = {k: float(df[k].mean()) for k in df}
    s.update({k + "_sd": float(df[k].std(ddof=1)) for k in df})
    s["fold_auc_mean"], s["fold_auc_sd"] = float(res["fold_auc"].mean()), float(res["fold_auc"].std(ddof=1))
    for k, tag in enumerate(("t80", "youden")):
        tp, fn, fp, tn = conf[:, k].sum(0) / R
        s[f"sens_{tag}"], s[f"spec_{tag}"] = tp / (tp + fn), tn / (tn + fp)
        s[f"ppv_{tag}"], s[f"npv_{tag}"] = tp / max(tp + fp, 1e-9), tn / max(tn + fn, 1e-9)
    # bootstrap CI of AUC from repeat-averaged OOF predictions
    pm = P.mean(0)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        bs.append(roc_auc_score(y[i], pm[i]))
    s["auc_ci_lo"], s["auc_ci_hi"] = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
    return s


def save(obj, name):
    with open(os.path.join(OUT, name), "wb") as f:
        pickle.dump(obj, f)


def loadp(name):
    with open(os.path.join(OUT, name), "rb") as f:
        return pickle.load(f)
