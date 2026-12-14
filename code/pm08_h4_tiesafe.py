"""PM-08: H4 level shift for S_seed recomputed tie-safely (DEVIATIONS.md D3). Analysis only.
S_seed is rounded to 1e-10 so that exact ties (LR: S_seed = 1 up to 1e-16) are ties; Cliff's delta, Mann-Whitney U,
Holm over the 6 models. Usage: python pm08_h4_tiesafe.py <results dir>  -> table_h4_sseed_tiesafe.csv"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
RES = sys.argv[1]
s = pd.read_csv(os.path.join(RES, "seedstudy.csv")); s["S_seed"] = s.S_seed.round(10)
out = []
for rv in ("base", "k6"):
    rows = []
    for m in ["LR", "DT", "RF", "ET", "GBM", "MLP"]:
        a = s[(s.variant == "base") & s.task.str.startswith("S") & (s.model == m)].S_seed.to_numpy()
        b = s[(s.variant == rv) & s.task.str.startswith("R") & (s.model == m)].S_seed.to_numpy()
        d = float(np.sign(a[:, None] - b[None, :]).mean())
        p = 1.0 if (np.all(a == a[0]) and np.all(b == a[0])) else float(mannwhitneyu(a, b).pvalue)
        rows.append({"real_variant": rv, "model": m, "syn_mean": a.mean(), "real_mean": b.mean(), "cliffs_delta": d, "p": p})
    df = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    df["p_holm"] = np.maximum.accumulate([min(1.0, (len(df) - i) * p) for i, p in enumerate(df.p)])
    out.append(df)
pd.concat(out).to_csv(os.path.join(RES, "table_h4_sseed_tiesafe.csv"), index=False)
print(pd.concat(out).round(4).to_string(index=False))
