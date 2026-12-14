"""Bootstrap distribution of the pooled tau_b behind H1-H3 (figure only; no new test).
Same data, resampling scheme, random seed (0) and number of resamples (10,000) as pm08_supplement.py, so the CIs must match
table_transfer_supplement.csv; the script stops if they do not.  Usage: python pm08_bootstrap_distribution.py <results dir>"""
import os, sys, types
import numpy as np, pandas as pd
RES = sys.argv[1]; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pm08_supplement.py"), encoding="utf8").read()
ns = types.ModuleType("sup"); exec(compile(src.split("PART = os.path.join")[0], "pm08_supplement.py", "exec"), ns.__dict__)   # definitions only
from scipy.stats import rankdata
def pooled(v):
    R = {t: rankdata(-np.round(v[t].mean(0), 10)) for t in v}
    s = np.mean([R[t] for t in ns.SYN], 0); r = np.mean([R["R1_metropt"], np.mean([R[t] for t in ns.HYD], 0)], 0)
    return ns.kendall(-np.round(s, 10), -np.round(r, 10))
ref = pd.read_csv(os.path.join(RES, "table_transfer_supplement.csv")); ref = ref[ref.analysis == "main"].set_index("quantity"); rows = []
for q in ("test_ap", "dF", "S_seed"):
    rr = np.random.default_rng(0); vals, ids = ns.rep_values(q); b = np.array([pooled(ns.boot(vals, ids, q, rr)) for _ in range(10_000)])
    lo, hi = np.quantile(b, (1 - ns.LV) / 2), np.quantile(b, 1 - (1 - ns.LV) / 2)
    assert abs(lo - ref.tau_pooled_lo[q]) < 1e-9 and abs(hi - ref.tau_pooled_hi[q]) < 1e-9, (q, lo, hi, ref.loc[q])
    u, c = np.unique(np.round(b, 6), return_counts=True); rows += [{"quantity": q, "tau_b": x, "count": n} for x, n in zip(u, c)]
    print(q, round(lo, 4), round(hi, 4), "share <= 0:", (b <= 0).mean(), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, "table_bootstrap_distribution.csv"), index=False)
