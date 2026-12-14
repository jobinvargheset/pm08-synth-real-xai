"""Recompute the main numbers from the per-run output and compare them with the stored tables. No training; a few minutes.
Usage: python code/verify_results.py <work dir>      (run unpack_results.py first)"""
import glob, json, os, sys, types
import numpy as np, pandas as pd
RES = os.path.join(sys.argv[1], "results"); HERE = os.path.dirname(os.path.abspath(__file__)); fails = 0
def check(name, ok):
    global fails; fails += not ok; print("OK  " if ok else "FAIL", name, flush=True)
src = open(os.path.join(HERE, "pm08_supplement.py"), encoding="utf8").read().split("PART = os.path.join")[0]   # definitions only
sys.argv = [sys.argv[0], RES]; S = types.ModuleType("sup"); exec(compile(src, "pm08_supplement.py", "exec"), S.__dict__)

J = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(RES, "runs", "*.json"))]); R = pd.read_csv(os.path.join(RES, "runs.csv"))
check("1,080 run files, 1,080 rows in runs.csv", len(J) == 1080 and len(R) == 1080)
a, b = J.set_index("job").test_ap.astype(float), R.set_index("job").test_ap
check("test AUPRC in runs.csv equals the run files", np.allclose(a.sort_index(), b.sort_index(), atol=1e-9))
M = pd.read_csv(os.path.join(RES, "table_main.csv")).set_index(["variant", "task", "model"]); G = R.groupby(["variant", "task", "model"])
check("mean AUPRC and faithfulness gain in table_main.csv (Table 2)", all(np.allclose(G[q].mean().reindex(M.index), M[q + "_mean"], atol=1e-9) for q in ("test_ap", "dF")))
check("seed stability recomputed from the SHAP values (seedstudy.csv)", np.allclose(S.ss.set_index(["variant", "task", "rep", "model"]).S_seed.sort_index(),
      pd.read_csv(os.path.join(RES, "seedstudy.csv")).set_index(["variant", "task", "rep", "model"]).S_seed.sort_index(), atol=1e-9))
T = pd.read_csv(os.path.join(RES, "table_transfer_supplement.csv"))
for r in T.itertuples():
    rv, syn, w = r.real_variant, S.SYN[1:] if r.analysis == "S3_no_any" else S.SYN, "unweighted" if r.analysis == "S2_unweighted" else "dataset"
    vals, ids = S.rep_values(r.quantity, rv); s = S.stats(vals, syn, w)
    check(f"{r.analysis} {r.quantity}: pooled tau_b {s['tau_pooled']:.3f}, SR {s['tau_SR']:.3f}, RR {s['tau_RR']:.3f}", all(abs(s[k] - getattr(r, k)) < 1e-9 for k in ("tau_pooled", "tau_SR", "tau_RR")))
for q in ("test_ap", "dF"):       # planned 98.33% intervals, 10,000 resamples, seed 0 (S_seed: pm08_bootstrap_distribution.py)
    rr = np.random.default_rng(0); vals, ids = S.rep_values(q); t = T[(T.analysis == "main") & (T.quantity == q)].iloc[0]
    x = np.array([S.stats(S.boot(vals, ids, q, rr), S.SYN, "dataset")["tau_pooled"] for _ in range(10_000)]); lo, hi = np.quantile(x, [(1 - S.LV) / 2, 1 - (1 - S.LV) / 2])
    check(f"main {q}: 98.33% CI [{lo:.3f}, {hi:.3f}]", abs(lo - t.tau_pooled_lo) < 1e-9 and abs(hi - t.tau_pooled_hi) < 1e-9)
print("all checks passed" if not fails else f"{fails} checks FAILED"); sys.exit(fails > 0)
