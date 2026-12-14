"""PM-08: Monte Carlo convergence of the H1 bootstrap bound (exploratory, DEVIATIONS.md D4) and the plan's normalised-mean dF.
1,000,000 resamples, plan's scheme (repetitions within task). Usage: python pm08_h1_convergence.py <results dir>"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import rankdata
RES = sys.argv[1]; M = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]; REAL = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
df = pd.read_csv(os.path.join(RES, "runs.csv")); df = df[df.variant == "base"]; i, j = np.triu_indices(6, 1)
def tau(A, B):
    a = np.sign(np.round(A[:, i] - A[:, j], 10)); b = np.sign(np.round(B[:, i] - B[:, j], 10))
    d = np.sqrt((a != 0).sum(1) * (b != 0).sum(1)); return np.where(d > 0, (a * b).sum(1) / np.where(d > 0, d, 1), 0.)
out = []
for q, total in (("test_ap", 1_000_000), ("dF", 100_000), ("dF_norm", 100_000), ("dF_norm_median", 100_000)):
    V = {t: df[df.task == t].pivot(index="rep", columns="model", values=q)[M].dropna().to_numpy() for t in SYN + REAL}
    g = np.random.default_rng(20261212); T = []
    f = lambda R: tau(np.mean([R[t] for t in SYN], 0), (R["R1_metropt"] + np.mean([R[t] for t in REAL[1:]], 0)) / 2)
    pt = f({t: rankdata(-np.round(V[t].mean(0, keepdims=True), 10), axis=1) for t in V})[0]
    for _ in range(total // 50_000):
        T.append(f({t: rankdata(-np.round(A[g.integers(len(A), size=(50_000, len(A)))].mean(1), 10), axis=1) for t, A in V.items()}))
    x = np.concatenate(T); s = (x <= 1e-12).mean()
    out.append(dict(quantity=q, n_boot=total, tau=pt, lo=np.quantile(x, .05 / 6), hi=np.quantile(x, 1 - .05 / 6), share_le0=s, mc_se=np.sqrt(s * (1 - s) / total), cutoff=.05 / 6))
O = pd.DataFrame(out); O.to_csv(os.path.join(RES, "table_referee_checks_h1_convergence.csv"), index=False); print(O.round(5).to_string(index=False))
