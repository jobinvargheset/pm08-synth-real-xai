"""PM-08 submission figures (300 dpi PNG + vector PDF). Usage: python make_figures_v2.py <results dir> <out dir>
Main: Figure_1..4. Supplementary: Figure_S1..S3 (10 x 10 task tau_b matrices)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
RES, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#555555"
MODELS = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]; REAL = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
LAB = dict(zip(SYN + REAL, ["Any failure", "HDF", "PWF", "OSF", "TWF", "MetroPT-3", "Cooler", "Valve", "Pump", "Accumulator"]))
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans", "mathtext.default": "it", "pdf.fonttype": 42})
TAU = r"$\tau_\mathrm{b}$"; DF = r"$\Delta F$"; SS = r"$S_\mathrm{seed}$"
def save(fig, n):
    fig.savefig(os.path.join(OUT, n + ".png"), dpi=300); fig.savefig(os.path.join(OUT, n + ".pdf")); plt.close(fig)

t = pd.read_csv(os.path.join(RES, "table_transfer_supplement.csv")); c = pd.read_csv(os.path.join(RES, "table_referee_checks_transfer.csv")); h = pd.read_csv(os.path.join(RES, "table_referee_checks_h1_convergence.csv"))
c = c[(c.real_side == "pooled real") & (c.seed == 0)]
Q = [("test_ap", "Accuracy (H1)"), ("dF", f"Faithfulness {DF} (H2)"), ("S_seed", f"Stability {SS} (H3)")]
rows = ["Main analysis", "A1: six features", "A2: equal task weights", 'A3: no "any failure"', "A4: threshold 0.10", "Without LR", "Normalised, mean", "Normalised, median"]
def get(q, r):
    an = {0: "main", 1: "S1_k6", 2: "S2_unweighted", 3: "S3_no_any", 4: "S4_thr010"}
    if r < 5: x = t[(t.analysis == an[r]) & (t.quantity == ("dF_010" if (r == 4 and q == "dF") else q))]; k = ("tau_pooled", "tau_pooled_lo", "tau_pooled_hi")
    elif r == 5: x = c[(c.check == "without LR") & (c.quantity == q)]; k = ("tau", "lo", "hi")
    else: x = h[h.quantity == {6: "dF_norm", 7: "dF_norm_median"}[r]] if q == "dF" else h[:0]; k = ("tau", "lo", "hi")
    return None if not len(x) else [float(x.iloc[0][i]) for i in k]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
for ax, (q, title) in zip(axs, Q):
    for r in range(8):
        v = get(q, r); y = 8 - r - (0.6 if r > 4 else 0)
        if v is None: continue
        col = BLUE if r == 0 else GREY
        ax.plot(v[1:], [y, y], color=col, lw=2, solid_capstyle="butt", ls="-" if r < 5 else (0, (2, 1)))
        ax.plot(v[0], y, "o" if r < 5 else "D", ms=6 if r < 5 else 5, color=col if r < 5 else "white", mec=col if r > 4 else "white", mew=1.3, zorder=3)
        ax.text(1.09, y, f"{v[0]:.2f}", va="center", ha="left", fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=0.8); ax.axhline(3.2, color="#cccccc", lw=0.7)
    ax.set_xlim(-0.5, 1.05); ax.set_ylim(-0.2, 8.6); ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_title(title, fontsize=8, loc="left", color=INK); ax.set_xlabel(f"{TAU}, synthetic vs real")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
axs[0].set_yticks([8 - r - (0.6 if r > 4 else 0) for r in range(8)]); axs[0].set_yticklabels(rows)
fig.tight_layout(w_pad=1.6); save(fig, "Figure_1")

tm = pd.read_csv(os.path.join(RES, "table_main.csv")); tm = tm[tm.variant == "base"]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
for ax, (col, title) in zip(axs, [("test_ap_mean", "AUPRC"), ("dF_mean", DF), ("S_seed", SS)]):
    P = tm.pivot(index="task", columns="model", values=col).reindex(index=SYN + REAL, columns=MODELS)
    if col != "S_seed":   # complete cases (all six models), as in the transfer test
        rr = pd.read_csv(os.path.join(RES, "runs.csv")); rr = rr[rr.variant == "base"]
        P = pd.DataFrame({k: rr[rr.task == k].pivot(index="rep", columns="model", values=col[:-5])[MODELS].dropna().mean() for k in SYN + REAL}).T
    Rk = np.vstack([rankdata(-np.round(P.loc[k].to_numpy(float), 10)) for k in P.index])
    if True:
        s, r = Rk[:5].mean(0), (Rk[5] + Rk[6:].mean(0)) / 2; print(title, "pooled syn", dict(zip(MODELS, s.round(2))), "real", dict(zip(MODELS, r.round(2))))
    ax.imshow(Rk, cmap="Blues_r", vmin=1, vmax=8.5, aspect="auto")
    for i in range(10):
        for j in range(6):
            v = Rk[i, j]; ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=7, color="white" if v <= 3.5 else INK)
    ax.axhline(4.5, color="white", lw=4); ax.set_xticks(range(6)); ax.set_xticklabels(MODELS); ax.set_title(f"Rank by {title}", fontsize=8, loc="left", color=INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
axs[0].set_yticks(range(10)); axs[0].set_yticklabels([LAB[x] for x in SYN + REAL]); fig.tight_layout(); save(fig, "Figure_2")

ss = pd.read_csv(os.path.join(RES, "seedstudy.csv")); ss["S_seed"] = ss.S_seed.round(10); ss = ss[ss.variant == "base"]
fig, ax = plt.subplots(figsize=(5.0, 3.0)); rng = np.random.default_rng(0)
for j, m in enumerate(MODELS):
    for grp, col, mk, dx, lb in [(SYN, BLUE, "o", -0.18, "AI4I (synthetic)"), (REAL, ORANGE, "s", 0.18, "Real data")]:
        x = ss[(ss.model == m) & ss.task.isin(grp)]; v = x.groupby("task").S_seed.mean()
        ax.scatter(j + dx + rng.uniform(-0.07, 0.07, len(x)), x.S_seed, s=8, color=col, marker=mk, alpha=0.35, linewidths=0)
        ax.scatter(j + dx + np.linspace(-0.08, 0.08, 5), v, s=26, facecolor="white", edgecolor=col, marker=mk, linewidths=1.2, zorder=3, label=lb if j == 0 else None)
ax.set_xticks(range(6)); ax.set_xticklabels(MODELS); ax.set_ylabel(f"{SS} (mean pairwise {TAU})"); ax.set_ylim(0, 1.05)
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2); fig.tight_layout(); save(fig, "Figure_3")

g = pd.read_csv(os.path.join(RES, "table_gt_recovery_runs.csv")).dropna(subset=["dF"])
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharex=True, sharey=True)
for ax, k in zip(axs, SYN[1:]):
    x = g[g.task == k]; ax.scatter(g.dF, g.GT_share, s=4, color="#dddddd", linewidths=0); ax.scatter(x.dF, x.GT_share, s=10, color=BLUE, alpha=0.6, linewidths=0)
    ax.set_title(f"{LAB[k]}: " + r"$\rho$" + f" = {spearmanr(x.dF, x.GT_share).statistic:.2f}".replace("-", "−"), fontsize=8, loc="left", color=INK); ax.set_xlabel(DF)
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Importance on\nground-truth features"); fig.tight_layout(); save(fig, "Figure_4")

for n, (q, title) in enumerate(Q, 1):
    M = pd.read_csv(os.path.join(RES, f"table_tau_matrix_{q}.csv"), index_col=0).to_numpy(float)
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(10):
        for j in range(10): ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.5, color="white" if abs(M[i, j]) > 0.7 else INK)
    ax.axhline(4.5, color=INK, lw=1); ax.axvline(4.5, color=INK, lw=1); L = [LAB[x] for x in SYN + REAL]
    ax.set_xticks(range(10)); ax.set_xticklabels(L, rotation=45, ha="right"); ax.set_yticks(range(10)); ax.set_yticklabels(L); ax.tick_params(length=0)
    fig.colorbar(im, label=TAU, shrink=0.8); fig.tight_layout(); save(fig, f"Figure_S{n}")
