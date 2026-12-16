"""Stage 1: repeated nested CV for all model x feature-set combinations (primary outcome)."""
import sys, json, time
from common import *

REP = int(os.environ.get("REPEATS", 5))
d = load()
print("N", len(d), "pos", int(d.y.sum()), "prev", d.y.mean(), flush=True)
combos = [("LR", k) for k in FEATSETS] + \
         [(m, f) for m in ("ENet", "RF", "XGB") for f in ("Covariates", "Clinical scales", "Full")]
results, summ = {}, {}
for m, f in combos:
    t = time.time()
    r = nested_cv(d, m, f, n_repeats=REP)
    results[(m, f)] = r
    summ[f"{m}|{f}"] = summarize(r)
    print(f"{m:5s} {f:16s} AUC {summ[f'{m}|{f}']['auc']:.3f} "
          f"[{summ[f'{m}|{f}']['auc_ci_lo']:.3f}-{summ[f'{m}|{f}']['auc_ci_hi']:.3f}] "
          f"slope {summ[f'{m}|{f}']['slope']:.2f} {time.time()-t:.0f}s", flush=True)
    save(results, "s1_results.pkl")
    json.dump(summ, open(os.path.join(OUT, "s1_summary.json"), "w"), indent=1)
