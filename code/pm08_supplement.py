"""PM-08 supplementary transfer analysis (run after pm08.py --analyse; analysis only, no training).

Fills three gaps of the in-notebook analysis (see DEVIATIONS.md D2):
  * H1-H3 transfer CIs (main, S1 k6, S3) with the pre-registered 10,000 bootstrap resamples (the notebook used 2,000);
  * S2 (unweighted real pooling) with CIs (the notebook gave point estimates only);
  * S4 (faithfulness threshold 0.10) as a transfer test of H2 (the notebook gave per-job values only).
  * ties: model means are rounded to 1e-10 before ranking, so exact ties (e.g. S_seed = 1) are ranked as ties (D3).
The resampling scheme is the notebook's: repetitions resampled within each task; for S_seed the 10 seeds are also
resampled within each split and S_seed is recomputed from the pairwise tau matrices of the stored seed-study SHAP values.

Usage: python pm08_supplement.py <results dir> [n_boot]
Writes <results dir>/table_transfer_supplement.csv and prints a markdown table.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

RES = sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
LV = 1 - 0.05 / 3
MODELS = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]
REAL = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
HYD = REAL[1:]


def kendall(a, b):
    t = kendalltau(a, b).statistic
    return 0.0 if np.isnan(t) else float(t)


df = pd.read_csv(os.path.join(RES, "runs.csv"))
s4 = pd.read_csv(os.path.join(RES, "table_s4_faith_threshold010.csv"))
df = df.merge(s4[["job", "dF_010"]], on="job", how="left")

# seed-study tau matrices, recomputed from phi/*.npz exactly as in pm08.analyse
seedT, ssrows = {}, []
for p in sorted(glob.glob(os.path.join(RES, "phi", "*.npz"))):
    jid = os.path.basename(p)[:-4]
    v, t, r, m = jid.split("__"); r = int(r[1:])
    P = np.load(p)["seed_phi"]
    if P.size == 0:
        continue
    I = np.abs(P).mean(1); I = I / np.maximum(I.sum(1, keepdims=True), 1e-12)
    T = np.array([[kendall(a, b) for b in I] for a in I])
    seedT[(v, t, r, m)] = T
    ssrows.append({"variant": v, "task": t, "rep": r, "model": m, "S_seed": T[np.triu_indices(len(T), 1)].mean()})
ss = pd.DataFrame(ssrows)


def rep_values(q, rv="base"):
    """task -> (reps x models); synthetic tasks always use the base variant, real tasks use rv."""
    out, ids = {}, {}
    for t in SYN + REAL:
        vv = "base" if t in SYN else rv
        if q == "S_seed":
            W = ss[(ss.variant == vv) & (ss.task == t)].pivot(index="rep", columns="model", values="S_seed")
        else:
            W = df[(df.variant == vv) & (df.task == t)].pivot(index="rep", columns="model", values=q)
        W = W.reindex(columns=MODELS).dropna()
        if len(W):
            out[t] = W.to_numpy(float); ids[t] = (vv, W.index.to_list())
    return out, ids


def boot(vals, ids, q, rr):
    out = {}
    for t, A in vals.items():
        idx = rr.choice(len(A), len(A))
        if q != "S_seed":
            out[t] = A[idx]; continue
        B = np.empty_like(A)
        for a, i in enumerate(idx):
            for j, m in enumerate(MODELS):
                T = seedT[(ids[t][0], t, ids[t][1][i], m)]
                sd = rr.choice(len(T), len(T))
                S = T[sd[:, None], sd[None, :]]
                ok = np.triu(sd[:, None] != sd[None, :], 1)
                B[a, j] = S[ok].mean() if ok.any() else A[i, j]
        out[t] = B
    return out


def stats(vals, syn, weighting):
    R = {t: rankdata(-np.round(vals[t].mean(0), 10)) for t in vals}   # exact ties ranked as ties (D3)
    S_pool = np.mean([R[t] for t in syn], 0)
    if weighting == "dataset":
        R_pool = np.mean([R["R1_metropt"], np.mean([R[t] for t in HYD], 0)], 0)
    else:
        R_pool = np.mean([R[t] for t in REAL], 0)
    tSR = np.mean([kendall(R[a], R[b]) for a in syn for b in REAL])
    tRR = np.mean([kendall(R["R1_metropt"], R[b]) for b in HYD])
    return {"tau_pooled": kendall(-np.round(S_pool, 10), -np.round(R_pool, 10)), "tau_SR": tSR, "tau_RR": tRR, "SR_minus_RR": tSR - tRR}


PART = os.path.join(RES, f"table_transfer_supplement_{NB}.partial.jsonl")   # resumable: one line per finished analysis
done = {}
if os.path.exists(PART):
    for ln in open(PART):
        r = json.loads(ln); done[(r["analysis"], r["quantity"])] = r
rows = []
Q3 = ("test_ap", "dF", "S_seed")
specs = ([("main", q, "base", SYN, "dataset") for q in Q3] + [("S1_k6", q, "k6", SYN, "dataset") for q in Q3]
         + [("S2_unweighted", q, "base", SYN, "unweighted") for q in Q3] + [("S3_no_any", q, "base", SYN[1:], "dataset") for q in Q3]
         + [("S4_thr010", "dF_010", "base", SYN, "dataset")])
cache = {}
for name, q, rv, syn, w in specs:
    if (name, q) in done:
        rows.append(done[(name, q)]); continue
    rr = np.random.default_rng(0)
    if (q, rv) not in cache:
        cache[(q, rv)] = rep_values(q, rv)
    vals, ids = cache[(q, rv)]
    pt = stats(vals, syn, w)
    bs = [stats(boot(vals, ids, q, rr), syn, w) for _ in range(NB)]
    row = {"analysis": name, "quantity": q, "real_variant": rv, "n_boot": NB, **pt}
    for k in ("tau_pooled", "SR_minus_RR"):
        x = np.array([b[k] for b in bs])
        row[k + "_lo"], row[k + "_hi"] = np.quantile(x, (1 - LV) / 2), np.quantile(x, 1 - (1 - LV) / 2)
    row["decision"] = "transfers" if row["tau_pooled_lo"] > 0 else ("reverses" if row["tau_pooled_hi"] < 0 else "no evidence of transfer")
    row["vs_real_to_real"] = ("worse than real-to-real" if row["SR_minus_RR_hi"] < 0 else
                              "better than real-to-real" if row["SR_minus_RR_lo"] > 0 else "not credibly different")
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    rows.append(row)
    with open(PART, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(name, q, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("analysis", "quantity")}, flush=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "table_transfer_supplement.csv"), index=False)
print(out.round(3).to_markdown(index=False))
