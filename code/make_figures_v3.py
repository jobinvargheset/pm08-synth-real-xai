"""PM-08: additional figures (300 dpi PNG + PDF). Every data panel is drawn from the prepared task data or the stored results; no model is trained.
Usage: python make_figures_v3.py <pm08_work dir> <out dir> [name ...]
  design      study design (schematic)                 data3d     task data in three dimensions
  boot        bootstrap distribution of tau_b          criteria3d accuracy, faithfulness and stability together
  regret      AUPRC lost by each model on real tasks   seedimp    SHAP importance seed by seed
  shap3d      SHAP values against the AI4I rules       gtimp      SHAP importance by feature, AI4I failure modes
  corr        feature correlation (supplement)"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from scipy.stats import rankdata, kendalltau
W, OUT = sys.argv[1], sys.argv[2]; ONLY = sys.argv[3:]; RES = os.path.join(W, "results"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YEL, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#191919", "#555555"
MODELS = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]; REAL = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
LAB = dict(zip(SYN + REAL, ["Any failure", "HDF", "PWF", "OSF", "TWF", "MetroPT-3", "Cooler", "Valve", "Pump", "Accumulator"]))
FN = ["Type", "Air temp.", "Process temp.", "Speed", "Torque", "Tool wear"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans", "mathtext.default": "it", "pdf.fonttype": 42})
TAU = r"$\tau_\mathrm{b}$"; DF = r"$\Delta F$"; SS = r"$S_\mathrm{seed}$"
mn = lambda s: str(s).replace("-", "−")
def save(fig, n, **k): fig.savefig(os.path.join(OUT, n + ".png"), dpi=300, **k); fig.savefig(os.path.join(OUT, n + ".pdf"), dpi=300, **k); plt.close(fig)
task = lambda t: np.load(os.path.join(W, "cache", "tasks", t + ".npz"))
def ax3(ax, el, az, labs, pad=-4, zoom=1.0):
    ax.view_init(el, az); ax.grid(True)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.set_pane_color((1, 1, 1, 0)); a._axinfo["grid"].update(color="#dddddd", linewidth=0.5); a.line.set_color(INK2)
    ax.set_xlabel(labs[0], labelpad=pad, fontsize=7.5); ax.set_ylabel(labs[1], labelpad=pad, fontsize=7.5); ax.set_zlabel(labs[2], labelpad=pad, fontsize=7.5); ax.tick_params(labelsize=6.5, pad=-2); ax.set_box_aspect((4, 4, 3.1), zoom=zoom)
FIG = {}
def reg(f): FIG[f.__name__] = f; return f

@reg
def design():
    fig, ax = plt.subplots(figsize=(7.2, 3.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
    def shade(c, k): r = np.array(matplotlib.colors.to_rgb(c)); return tuple(r * k if k < 1 else r + (1 - r) * (k - 1))
    def box(x, y, w, h, c, t="", d=2.2, fs=6.8, tc=INK, b=False):
        for pts, k in (([(x, y + h), (x + w, y + h), (x + w + d, y + h + d * .8), (x + d, y + h + d * .8)], 1.35), ([(x + w, y), (x + w, y + h), (x + w + d, y + h + d * .8), (x + w + d, y + d * .8)], .72)):
            ax.add_patch(Polygon(pts, fc=shade(c, k), ec="white", lw=.7))
        ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=.7)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.25, fontweight="bold" if b else None)
    def arr(a, b): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=1.1, color=INK2, shrinkA=0, shrinkB=0))
    LB, LO, LG = "#b6d5f8", "#fbcdb5", "#e4e4e4"
    for x, t in ((0.5, "1  Data"), (21.5, "2  Splits"), (39, "3  Models"), (56.5, "4  Measurements"), (79.5, "5  Transfer test")): ax.text(x, 50, t, fontsize=8, fontweight="bold", color=INK, va="center")
    box(.5, 27, 15.5, 16, LB, "Synthetic\nAI4I 2020\n5 tasks\n6 features"); box(.5, 4, 15.5, 16, LO, "Real\nMetroPT-3: 1 task,\n30 features\nHydraulic rig: 4 tasks,\n34 features", fs=6)
    for y, t in ((32, "Training"), (20.5, "Validation"), (9, "Test")): box(21.5, y, 11.5, 8, LG, t)
    ax.text(28, 3.6, "by tool life, setting or\nfailure block (never by\nrow); 12 repetitions", fontsize=6, ha="center", va="center", color=INK2)
    for i, m in enumerate(MODELS[::-1]): box(39, 8.5 + i * 5.6, 11, 4.2, "#6aabf1" if m != "LR" else "#9dc8f7", m, d=1.8, b=True)
    ax.text(45.5, 4.2, "15 random-search\ntrials each", fontsize=6, ha="center", va="center", color=INK2)
    box(56.5, 33.5, 16.5, 9, LG, "Accuracy\ntest AUPRC"); box(56.5, 20, 16.5, 9, LG, "SHAP faithfulness\ngain " + DF); box(56.5, 6.5, 16.5, 9, LG, "SHAP stability " + SS + "\n10 training seeds", fs=6.4)
    box(79.5, 33.5, 16.5, 9, LB, "Ranking of models\non synthetic tasks"); box(79.5, 20, 16.5, 9, LO, "Ranking of models\non real tasks"); box(79.5, 6.5, 16.5, 9, LG, TAU + " with 98.33% CI:\nlower bound > 0?", fs=6.6)
    arr((18.6, 35), (21.2, 30)); arr((18.6, 12), (21.2, 18)); arr((35.6, 25), (38.7, 25)); arr((52.2, 30), (56.2, 38)); arr((52.2, 25), (56.2, 25)); arr((52.2, 20), (56.2, 11))
    arr((75.6, 38), (79.2, 38)); arr((75.6, 25), (79.2, 25)); ax.plot([77.4, 77.4], [11.5, 38], color=INK2, lw=1.1); ax.plot([75.6, 77.4], [11.5, 11.5], color=INK2, lw=1.1)
    ax.plot([98.2, 99.3, 99.3], [38, 38, 12], color=INK2, lw=1.1); ax.plot([98.2, 99.3], [25, 25], color=INK2, lw=1.1); arr((99.3, 12), (98, 12))
    fig.subplots_adjust(0.005, 0.005, .995, .995); save(fig, "design")

@reg
def data3d():
    d = {t: task(t) for t in SYN}; X = d["S1_any"]["X"]; _, _, _, n, tq, w = X.T; rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.2, 6.0)); ax = fig.add_subplot(2, 2, 1, projection="3d", computed_zorder=False)
    bad = np.any([d[t]["y"] == 1 for t in SYN], 0); ok = rng.choice(np.where(~bad)[0], 1500, replace=False)
    ax.scatter(n[ok], tq[ok], w[ok], s=1.2, color="#c4c4c4", lw=0, depthshade=False, zorder=1)
    zz = np.array([0, 253.]); sp = np.linspace(1170, 2850, 60)
    for P in (3500, 9000):
        t = P / (sp * 2 * np.pi / 60); k = t <= 78; A, B = np.meshgrid(sp[k], zz); ax.plot_surface(A, np.tile(t[k], (2, 1)), B, color=ORANGE, alpha=.16, lw=0, zorder=0)
    tt = np.linspace(11000 / 253, 78, 30); A, B = np.meshgrid([1170, 1900.], tt); ax.plot_surface(A, B, 11000 / B, color=AQUA, alpha=.22, lw=0, zorder=0)
    for t, c, m in (("S2_HDF", BLUE, "o"), ("S3_PWF", ORANGE, "^"), ("S4_OSF", AQUA, "s"), ("S5_TWF", YEL, "D")):
        y = d[t]["y"] == 1; ax.scatter(n[y], tq[y], w[y], s=9, color=c, marker=m, lw=.25, edgecolor="white", depthshade=False, label=LAB[t], zorder=3)
    ax.set_xticks([1500, 2000, 2500]); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_zticks([0, 100, 200]); ax3(ax, 20, -58, ["Speed (rpm)", "Torque (Nm)", "Tool wear (min)"], zoom=1.08); ax.set_title("(a) AI4I 2020: failure modes and rules", fontsize=8, loc="left")
    ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.12), handletextpad=0, columnspacing=.8)
    for i, (t, ttl, p, q) in enumerate((("R1_metropt", "(b) MetroPT-3", "Failure or 2 h before", "Other windows"), ("R2_cooler", "(c) Hydraulic rig: cooler", "Most severe state", "Other states"), ("R5_accum", "(d) Hydraulic rig: accumulator", "Most severe state", "Other states")), 2):
        z = task(t); A = z["X"].astype(float); A = (A - A.mean(0)) / A.std(0); u, s, v = np.linalg.svd(A, full_matrices=False); pc = u[:, :3] * s[:3]; ev = 100 * s ** 2 / (s ** 2).sum(); y = z["y"] == 1; ok = np.where(~y)[0]; ok = rng.choice(ok, min(1500, len(ok)), replace=False)
        ax = fig.add_subplot(2, 2, i, projection="3d", computed_zorder=False); L = np.percentile(pc, [.2, 99.8], axis=0); inn = np.all((pc >= L[0]) & (pc <= L[1]), 1); print(t, "outside plotted range", (~inn).sum(), "explained", ev[:3].round(1))
        o = ok[inn[ok]]; f = np.where(y & inn)[0]
        ax.scatter(*pc[o].T, s=2.5, color="#b5b5b5", lw=0, depthshade=False, label=q, zorder=1); ax.scatter(*pc[f].T, s=5, color=ORANGE, marker="^", lw=0, depthshade=False, label=p, zorder=3)
        ax3(ax, 20, -58, [f"PC{k + 1} ({ev[k]:.0f}%)" for k in range(3)], zoom=1.08); [a.set_major_locator(matplotlib.ticker.MaxNLocator(5)) for a in (ax.xaxis, ax.yaxis, ax.zaxis)]; ax.set_title(ttl, fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.12), handletextpad=.1, markerscale=1.8, columnspacing=1)
    fig.subplots_adjust(.01, .07, .95, .96, wspace=.1, hspace=.25); save(fig, "data3d")

@reg
def boot():
    b = pd.read_csv(os.path.join(RES, "table_bootstrap_distribution.csv")); t = pd.read_csv(os.path.join(RES, "table_transfer_supplement.csv")); t = t[t.analysis == "main"].set_index("quantity")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, (q, ti) in zip(axs, (("test_ap", "Accuracy (H1)"), ("dF", f"Faithfulness {DF} (H2)"), ("S_seed", f"Stability {SS} (H3)"))):
        x = b[b.quantity == q]; n = x["count"].sum(); neg = x.tau_b <= 0; ax.vlines(x.tau_b, 0, 100 * x["count"] / n, color=np.where(neg, ORANGE, BLUE), lw=2)
        r = t.loc[q]; ax.axvline(0, color=INK2, lw=.8); ax.plot([r.tau_pooled_lo, r.tau_pooled_hi], [-1.6, -1.6], color=INK, lw=2, clip_on=False); ax.plot(r.tau_pooled, -1.6, "o", ms=5, color=INK, mec="white", clip_on=False)
        ax.text(.02, .97, TAU + r" $\leq$ 0: " + f"{100 * x['count'][neg].sum() / n:.2f}%", transform=ax.transAxes, va="top", fontsize=7, color=INK, bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
        ax.set_title(ti, fontsize=8, loc="left"); ax.set_xlabel(f"Bootstrap {TAU}"); ax.set_xlim(-.45, 1.05); ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("Resamples (%)"); axs[0].set_ylim(-3, None); axs[0].set_yticks([v for v in axs[0].get_yticks() if v >= 0]); fig.tight_layout(); save(fig, "boot")

def ranks():
    tm = pd.read_csv(os.path.join(RES, "table_main.csv")); tm = tm[tm.variant == "base"]; rr = pd.read_csv(os.path.join(RES, "runs.csv")); rr = rr[rr.variant == "base"]; o = {}; val = {}
    for q in ("test_ap", "dF", "S_seed"):
        P = tm.pivot(index="task", columns="model", values="S_seed").reindex(index=SYN + REAL, columns=MODELS) if q == "S_seed" else pd.DataFrame({k: rr[rr.task == k].pivot(index="rep", columns="model", values=q)[MODELS].dropna().mean() for k in SYN + REAL}).T
        R = np.vstack([rankdata(-np.round(P.loc[k].to_numpy(float), 10)) for k in P.index]); o[q] = (R[:5].mean(0), (R[5] + R[6:].mean(0)) / 2); val[q] = P
    return o, val

@reg
def criteria3d():
    o, val = ranks(); Q = ("test_ap", "dF", "S_seed"); fig = plt.figure(figsize=(7.2, 3.6)); ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False); z0 = .25
    for g, c, m, l in ((SYN, BLUE, "o", "AI4I (synthetic)"), (REAL, ORANGE, "s", "Real data")):
        v = np.array([[val[q].loc[k, j] for q in Q] for k in g for j in MODELS], float)
        for a in v: ax.plot([a[0]] * 2, [a[1]] * 2, [z0, a[2]], color=c, lw=.5, alpha=.35, zorder=1)
        ax.scatter(*v.T, s=15, color=c, marker=m, edgecolor="white", lw=.4, depthshade=False, label=l, zorder=3)
    ax.set_zlim(z0, 1); ax3(ax, 22, -125, ["AUPRC", DF, SS]); ax.set_zticks([.4, .6, .8, 1]); ax.set_title("(a) Values: 60 task–model pairs", fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.14), handletextpad=.1)
    ax = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    S, R = (np.array([o[q][i] for q in Q]).T for i in (0, 1)); print("syn", S.round(2).tolist(), "real", R.round(2).tolist())
    lab = []
    for j, m in enumerate(MODELS):
        ax.plot(*np.array([S[j], R[j]]).T, color=INK2, lw=1.1, zorder=2)
        for a, c in ((S[j], BLUE), (R[j], ORANGE)): ax.plot([a[0]] * 2, [a[1]] * 2, [6.3, a[2]], color=c, lw=.6, alpha=.45, zorder=1)
        dx, dy, ha = {"LR": (-7, 0, "right"), "DT": (0, 7, "center"), "RF": (7, 0, "left"), "ET": (-7, 0, "right"), "GBM": (-7, 1, "right"), "MLP": (2, -11, "center")}[m]; e = ("S", S[j])
        lab.append((m, e[1], dx, dy, ha))
    ax.scatter(*S.T, s=30, color=BLUE, marker="o", edgecolor="white", lw=.5, depthshade=False, zorder=4); ax.scatter(*R.T, s=30, color=ORANGE, marker="s", edgecolor="white", lw=.5, depthshade=False, zorder=4)
    ax.set_xlim(6.3, .7); ax.set_ylim(6.3, .7); ax.set_zlim(6.3, .7)
    for s in (ax.set_xticks, ax.set_yticks, ax.set_zticks): s(range(1, 7))
    ax3(ax, 22, -125, ["Accuracy rank", f"{DF} rank", f"{SS} rank"]); ax.set_title("(b) Mean ranks: synthetic to real", fontsize=8, loc="left")
    fig.subplots_adjust(.045, .1, .985, .95, wspace=.14); fig.canvas.draw()
    from mpl_toolkits.mplot3d import proj3d
    for m, e, dx, dy, ha in lab: x, y, _ = proj3d.proj_transform(*e, ax.get_proj()); ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=INK, fontweight="bold", zorder=9)
    save(fig, "criteria3d")

@reg
def regret():
    tm = pd.read_csv(os.path.join(RES, "table_main.csv")); P = tm[tm.variant == "base"].pivot(index="task", columns="model", values="test_ap_mean").reindex(index=REAL, columns=MODELS); G = 100 * (1 - P.div(P.max(1), axis=0)); print(G.round(1))
    fig, ax = plt.subplots(figsize=(5.2, 2.4)); im = ax.imshow(G, cmap="Blues", vmin=0, vmax=45, aspect="auto")
    for i in range(5):
        for j in range(6): v = G.iloc[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 30 else INK)
    ax.add_patch(Rectangle((2.5, -.5), 1, 5, fill=False, ec=ORANGE, lw=2, clip_on=False)); ax.set_xticks(range(6)); ax.set_xticklabels(MODELS); ax.set_yticks(range(5)); ax.set_yticklabels([LAB[k] for k in REAL]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, label="AUPRC lost (%)"); cb.outline.set_visible(False); fig.tight_layout(); save(fig, "regret")

@reg
def seedimp():
    hf = [str(x) for x in task("R2_cooler")["feats"]]; fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.3), gridspec_kw={"width_ratios": [6, 12]})
    for i, m in enumerate(("DT", "MLP")):
        for j, (t, names) in enumerate((("S1_any", FN), ("R2_cooler", [x.replace("_mean", " mean").replace("_sd", " SD") for x in hf]))):
            P = np.load(os.path.join(RES, "phi", f"base__{t}__r01__{m}.npz"))["seed_phi"]; I = np.abs(P).mean(1); I /= I.sum(1, keepdims=True)
            s = np.mean([kendalltau(I[a], I[b]).statistic for a in range(10) for b in range(a + 1, 10)]); k = np.argsort(-I.mean(0))[:12]; ax = axs[i, j]
            im = ax.imshow(I[:, k], cmap="Blues", vmin=0, vmax=.5, aspect="auto"); ax.set_xticks(range(len(k))); ax.set_xticklabels([names[a] for a in k], rotation=40, ha="right", rotation_mode="anchor", fontsize=6.5); ax.set_yticks([0, 4, 9]); ax.set_yticklabels([1, 5, 10]); ax.tick_params(length=0)
            print(m, t, "S", round(s, 3), "max", I.max().round(2), "top feature per seed", len(set(I.argmax(1)))); ax.set_title(f"{m}, {'AI4I any failure' if j == 0 else 'cooler (top 12 of 34)'}: {SS} = {s:.2f}", fontsize=8, loc="left")
            for q in ax.spines.values(): q.set_visible(False)
            ax.set_xticks(np.arange(len(k) + 1) - .5, minor=True); ax.set_yticks(np.arange(11) - .5, minor=True); ax.grid(which="minor", color="white", lw=.8); ax.tick_params(which="minor", length=0)
        axs[i, 0].set_ylabel("Training seed")
    fig.tight_layout(rect=(0, 0, .9, 1)); cax = fig.add_axes([.91, .3, .014, .45]); cb = fig.colorbar(im, cax=cax, extend="max", label="Share of SHAP importance"); cb.outline.set_visible(False); save(fig, "seedimp")

@reg
def shap3d():
    fig = plt.figure(figsize=(7.2, 3.8)); X = task("S1_any")["X"].astype(np.float32).astype(float); M = "ET"
    for i, (t, a, b, ttl) in enumerate((("S3_PWF", 3, 4, "(a) Power failure: torque + speed"), ("S4_OSF", 5, 4, "(b) Overstrain failure: torque + tool wear")), 1):
        r, p = [], []
        for f in sorted(glob.glob(os.path.join(RES, "phi", f"base__{t}__r*__{M}.npz"))): z = np.load(f); r.append(z["rows"]); p.append(z["phi"][:, [a, b]].sum(1))
        r, p = np.concatenate(r), np.concatenate(p); y = task(t)["y"][r] == 1; ax = fig.add_subplot(1, 2, i, projection="3d", computed_zorder=False); z0 = -.15; print(t, len(r), p.min().round(2), p.max().round(2), "mean failure", p[y].mean().round(2), "other", p[~y].mean().round(2))
        ax.scatter(X[r[~y], a], X[r[~y], b], p[~y], s=3, color="#a8a8a8", lw=0, depthshade=False, zorder=2, label="No failure"); ax.scatter(X[r[y], a], X[r[y], b], p[y], s=8, color=ORANGE, marker="^", lw=0, depthshade=False, zorder=3, label=f"{LAB[t]} failure")
        if t == "S3_PWF":
            s = np.linspace(1170, 2850, 80)
            for P in (3500, 9000): q = P / (s * 2 * np.pi / 60); k = q <= 77; ax.plot(s[k], q[k], np.full(k.sum(), z0), color=BLUE, lw=1.6, zorder=1)
            ax.set_xticks([1500, 2000, 2500])
        else:
            for P, l in ((11000, "-"), (12000, "--"), (13000, ":")): w = np.linspace(P / 77, 253, 60); ax.plot(w, P / w, np.full(60, z0), color=BLUE, lw=1.4, ls=l, zorder=1)
        ax.set_zlim(z0, 1); ax.set_yticks([0, 20, 40, 60, 80]); ax3(ax, 24, -60, [["Speed (rpm)", "Tool wear (min)"][i - 1], "Torque (Nm)", "Sum of two SHAP values"]); ax.set_title(ttl, fontsize=8, loc="left")
        h, l = ax.get_legend_handles_labels(); ax.legend(h + [Line2D([], [], color=BLUE, lw=1.5)], l + ["Rule"], frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.13), handletextpad=.3, markerscale=1.6, columnspacing=1)
    fig.subplots_adjust(.012, .1, .945, .95, wspace=.12); save(fig, "shap3d")

@reg
def gtimp():
    GT = {"S2_HDF": (1, 2, 3), "S3_PWF": (3, 4), "S4_OSF": (0, 4, 5), "S5_TWF": (5,)}; fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True); tot = []
    for ax, t in zip(axs, SYN[1:]):
        I = np.array([np.mean([json.load(open(os.path.join(RES, "runs", f"base__{t}__r{r:02d}__{m}.json")))["importance"] for r in range(12)], 0) for m in MODELS]); print(t, I.round(2).tolist()); tot.append(I[:, GT[t]].sum(1).mean())
        im = ax.imshow(I, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(6):
            for j in range(6):
                if I[i, j] >= .05: ax.text(j, i, f"{100 * I[i, j]:.0f}", ha="center", va="center", fontsize=6.3, color="white" if I[i, j] > .58 else INK)
        for j in GT[t]: ax.add_patch(Rectangle((j - .46, -.48), .92, 5.96, fill=False, ec=ORANGE, lw=1.5, clip_on=False))
        ax.set_xticks(range(6)); ax.set_xticklabels(FN, rotation=50, ha="right", rotation_mode="anchor", fontsize=6.5); ax.set_title(LAB[t], fontsize=8, loc="left"); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
    print("mean share on ground truth", np.round(tot, 3), np.mean(tot).round(3)); axs[0].set_yticks(range(6)); axs[0].set_yticklabels(MODELS); fig.tight_layout(w_pad=.6); save(fig, "gtimp")

@reg
def corr():
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7)); rows = []
    for ax, t, n in zip(axs, ("S1_any", "R1_metropt", "R2_cooler"), ("AI4I 2020", "MetroPT-3", "Hydraulic rig")):
        C = np.corrcoef(task(t)["X"].astype(float).T); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); A = np.abs(C) - 2 * np.eye(len(C)); m = A.max(1); rows.append(dict(data=n, features=len(C), median_max_abs_r=np.median(m), n_above_090=int((m > .9).sum())))
        ax.set_title(f"{n} ({len(C)} features)", fontsize=8, loc="left"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("Feature")
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_ylabel("Feature"); cb = fig.colorbar(im, ax=axs, label="Pearson correlation", shrink=.8); cb.outline.set_visible(False); print(pd.DataFrame(rows)); pd.DataFrame(rows).to_csv(os.path.join(RES, "table_feature_correlation.csv"), index=False); save(fig, "corr", bbox_inches="tight")

@reg
def facts():
    """Numbers quoted in the text next to the new figures -> results/table_figure_facts.csv"""
    R = []; A = lambda *a: R.append(a); X = task("S1_any")["X"]; ty, ta, tp, n, tq, w = X.T; P = tq * n * 2 * np.pi / 60; lim = np.array([11000, 12000, 13000])[ty.astype(int)]
    for t, k in (("S2_HDF", (tp - ta < 8.6) & (n < 1380)), ("S3_PWF", (P < 3500) | (P > 9000)), ("S4_OSF", tq * w > lim)): A("rule mismatches", t, "", int((k != (task(t)["y"] == 1)).sum()))
    hf = np.array([str(x) for x in task("R2_cooler")["feats"]]); C = np.abs(np.corrcoef(task("R2_cooler")["X"].T))
    for t in ("S1_any", "R2_cooler"):
        for m in ("DT", "MLP"):
            for r in range(3):
                I = np.abs(np.load(os.path.join(RES, "phi", f"base__{t}__r{r:02d}__{m}.npz"))["seed_phi"]).mean(1); I /= I.sum(1, keepdims=True); top = I.argmax(1); u = sorted(set(top)); key = f"{t} {m} split {r + 1}"
                A("S_seed", key, "", round(np.mean([kendalltau(I[a], I[b]).statistic for a in range(10) for b in range(a + 1, 10)]), 4)); A("distinct top features over 10 seeds", key, "; ".join(hf[u]) if t[0] == "R" else "; ".join(FN[a] for a in u), len(u))
                A("smallest share of the top feature", key, "", round(I.max(1).min(), 4)); A("largest share of the top feature", key, "", round(I.max(1).max(), 4))
                if t[0] == "R" and len(u) > 1: B = C[np.ix_(u, u)]; A("smallest |r| between the top features", key, "", round(B.min(), 3))
    for t, c in (("S3_PWF", [3, 4]), ("S4_OSF", [4, 5])):
        rr, pp = [], []
        for f in sorted(glob.glob(os.path.join(RES, "phi", f"base__{t}__r*__ET.npz"))): z = np.load(f); rr.append(z["rows"]); pp.append(z["phi"][:, c].sum(1))
        rr, pp = np.concatenate(rr), np.concatenate(pp); y = task(t)["y"][rr] == 1; A("explained rows (ET)", t, "", len(rr)); A("mean sum of SHAP, failures", t, "", round(pp[y].mean(), 3)); A("mean sum of SHAP, no failure", t, "", round(pp[~y].mean(), 3))
        if t == "S3_PWF":
            for l, k in (("low power", P[rr] < 3500), ("high power", P[rr] > 9000)): q = y & k; A("failures explained", t + " " + l, "", int(q.sum())); A("median sum of SHAP", t + " " + l, "", round(float(np.median(pp[q])), 3)); A("share with sum below 0.1", t + " " + l, "", round(float((pp[q] < .1).mean()), 3))
    d = pd.DataFrame(R, columns=["fact", "item", "detail", "value"]); d.to_csv(os.path.join(RES, "table_figure_facts.csv"), index=False); print(d.to_string())

for n, f in FIG.items():
    if not ONLY or n in ONLY: print("==", n); f()
