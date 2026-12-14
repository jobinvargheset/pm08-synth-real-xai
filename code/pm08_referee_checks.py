"""PM-08: exploratory checks added after the Step 2 review (DEVIATIONS.md D4). POST HOC, analysis only, no model refitted.
Vectorised re-implementation of the transfer bootstrap (so it also cross-checks pm08_supplement.py).
Usage: python pm08_referee_checks.py <results dir> [n_boot]   -> table_referee_checks_*.csv in <results dir>"""
import glob, itertools, os, sys
import numpy as np, pandas as pd
from scipy.stats import kendalltau, mannwhitneyu, rankdata, spearmanr, studentized_range
RES = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
MODELS = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]; REAL = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
df = pd.read_csv(os.path.join(RES, "runs.csv"))
seedT = {}
for p in sorted(glob.glob(os.path.join(RES, "phi", "base__*.npz"))):
    v, t, r, m = os.path.basename(p)[:-4].split("__")
    P = np.load(p)["seed_phi"]
    if P.size:
        I = np.abs(P).mean(1); I /= np.maximum(I.sum(1, keepdims=True), 1e-12)
        T = np.eye(len(I))
        for a, b in itertools.combinations(range(len(I)), 2):
            k = kendalltau(I[a], I[b]).statistic; T[a, b] = T[b, a] = 0.0 if np.isnan(k) else k
        seedT[(t, int(r[1:]), m)] = T

def means(q, t, g, models):
    """(1 + NB) x models: row 0 = point estimate, the rest = bootstrap means (same scheme as the plan)."""
    if q != "S_seed":
        W = df[(df.variant == "base") & (df.task == t)].pivot(index="rep", columns="model", values=q).reindex(columns=MODELS).dropna()
        A = W[models].to_numpy(float); ix = g.integers(len(A), size=(NB, len(A)))
        return np.vstack([A.mean(0), A[ix].mean(1)])
    reps = sorted({k[1] for k in seedT if k[0] == t}); iu = np.triu_indices(10, 1); out = np.zeros((1 + NB, len(models)))
    ix = g.integers(len(reps), size=(NB, len(reps)))
    for j, m in enumerate(models):
        out[0, j] = np.mean([seedT[(t, r, m)][iu].mean() for r in reps])
        Ts = np.stack([seedT[(t, r, m)] for r in reps])
        for c in range(len(reps)):
            sd = g.integers(10, size=(NB, 10)); S = Ts[ix[:, c][:, None, None], sd[:, :, None], sd[:, None, :]]
            ok = (sd[:, :, None] != sd[:, None, :]) & np.triu(np.ones((10, 10), bool), 1)
            out[1:, j] += (S * ok).sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1) / len(reps)
    return out

def rk(M): return rankdata(-np.round(M, 10), axis=1)
def tau(A, B):
    i, j = np.triu_indices(A.shape[1], 1); a = np.sign(np.round(A[:, i] - A[:, j], 10)); b = np.sign(np.round(B[:, i] - B[:, j], 10))
    d = np.sqrt((a != 0).sum(1) * (b != 0).sum(1)); return np.where(d > 0, (a * b).sum(1) / np.where(d > 0, d, 1), 0.0)
def ci(x, lv=1 - .05 / 3): return np.quantile(x[1:], (1 - lv) / 2), np.quantile(x[1:], 1 - (1 - lv) / 2)

rows = []
def transfer(label, q, models=MODELS, seed=0):
    g = np.random.default_rng(seed); R = {t: rk(means(q, t, g, models)) for t in SYN + REAL}
    S = np.mean([R[t] for t in SYN], 0); H = np.mean([R[t] for t in REAL[1:]], 0); M = R["R1_metropt"]
    for nm, X in (("pooled real", (M + H) / 2), ("MetroPT-3 only", M), ("hydraulic only", H)):
        x = tau(S, X); lo, hi = ci(x)
        # exact permutation p (one-sided): models relabelled at random on the real side
        perm = np.array(list(itertools.permutations(range(len(models)))))
        null = tau(np.repeat(S[:1], len(perm), 0), X[0][perm]); p = float((null >= x[0] - 1e-9).mean())
        rows.append(dict(check=label, quantity=q, real_side=nm, seed=seed, n_models=len(models), tau=x[0], lo=lo, hi=hi,
                         share_boot_le0=float((x[1:] <= 1e-12).mean()), perm_p_one_sided=p,
                         top_syn=models[int(S[0].argmin())], top_real=models[int(X[0].argmin())],
                         boot_share_top_syn=float((S[1:].argmin(1) == S[0].argmin()).mean())))
for q in ("test_ap", "dF", "S_seed"): transfer("main", q)
for s in range(1, 10): transfer("bootstrap seed", "test_ap", seed=s)
noLR = [m for m in MODELS if m != "LR"]
for q in ("test_ap", "dF", "S_seed"): transfer("without LR", q, noLR)
transfer("normalised dF (row median)", "dF_norm_median"); transfer("normalised dF, without LR", "dF_norm_median", noLR)
T = pd.DataFrame(rows); T.to_csv(os.path.join(RES, "table_referee_checks_transfer.csv"), index=False)
print(T.round(4).to_string(index=False))

# H4 at task level (n = 5 vs 5 tasks) and raw gaps, base vs k6
s = pd.read_csv(os.path.join(RES, "seedstudy.csv")); s["S_seed"] = s.S_seed.round(10)
out = []
for rv in ("base", "k6"):
    for m in MODELS:
        a = s[(s.variant == "base") & s.task.str.startswith("S") & (s.model == m)].groupby("task").S_seed.mean().round(10)
        b = s[(s.variant == rv) & s.task.str.startswith("R") & (s.model == m)].groupby("task").S_seed.mean().round(10)
        p = 1.0 if a.nunique() == b.nunique() == 1 else mannwhitneyu(a, b, method="exact" if not set(a) & set(b) else "auto").pvalue
        out.append(dict(real_variant=rv, model=m, syn_mean=a.mean(), real_mean=b.mean(), gap=a.mean() - b.mean(),
                        delta_task=np.sign(a.to_numpy()[:, None] - b.to_numpy()[None]).mean(), p=p, real_min=b.min(), real_max=b.max()))
L = pd.DataFrame(out)
for rv in ("base", "k6"):
    i = L[L.real_variant == rv].sort_values("p").index; L.loc[i, "p_holm"] = np.maximum.accumulate([min(1, (6 - k) * L.p[j]) for k, j in enumerate(i)])
L.to_csv(os.path.join(RES, "table_referee_checks_h4_task.csv"), index=False); print(L.round(4).to_string(index=False))

# H5: within task, within task x model, cell means
h = pd.read_csv(os.path.join(RES, "table_gt_recovery_runs.csv")); print(h.columns.tolist())
gt = [c for c in h.columns if "share" in c.lower()][0]
if "dF" not in h: h = h.merge(df[["job", "dF"]], on="job")
h = h[[c for c in h.columns if c in ("variant", "task", "rep", "model", "dF", gt)]].dropna()
o = [dict(group="all", n=len(h), rho=spearmanr(h.dF, h[gt]).statistic)]
for t, x in h.groupby("task"): o.append(dict(group="task " + t, n=len(x), rho=spearmanr(x.dF, x[gt]).statistic, gt_mean=x[gt].mean(), dF_mean=x.dF.mean()))
w = h.copy(); w["a"] = w.groupby("task").dF.rank(pct=True); w["b"] = w.groupby("task")[gt].rank(pct=True)
g = np.random.default_rng(0)
def r(x): return np.corrcoef(x.a, x.b)[0, 1]
cl = [x for _, x in w.groupby(["task", "rep"])]
bs = [r(pd.concat([cl[i] for i in g.integers(len(cl), size=len(cl))])) for _ in range(min(NB, 2000))]
o.append(dict(group="task-stratified ranks (bootstrap over task x repetition)", n=len(w), rho=r(w), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
w["c"] = w.groupby(["task", "model"]).dF.rank(pct=True); w["d"] = w.groupby(["task", "model"])[gt].rank(pct=True)
o.append(dict(group="within task x model ranks", n=len(w), rho=np.corrcoef(w.c, w.d)[0, 1]))
c = h.groupby(["task", "model"])[["dF", gt]].mean(); o.append(dict(group="24 task x model means", n=len(c), rho=spearmanr(c.dF, c[gt]).statistic))
O = pd.DataFrame(o); O.to_csv(os.path.join(RES, "table_referee_checks_h5.csv"), index=False); print(O.round(3).to_string(index=False))
f = pd.read_csv(os.path.join(RES, "table_friedman.csv")); f["nemenyi_CD_005"] = studentized_range.ppf(.95, 6, np.inf) / np.sqrt(2) * np.sqrt(42 / (6 * f.n_blocks))
f.to_csv(os.path.join(RES, "table_nemenyi_cd_all.csv"), index=False); print(f.nemenyi_CD_005.round(3).unique())
