"""PM-08: do model rankings and SHAP explanations found on synthetic AI4I 2020 transfer to real PdM data
(MetroPT-3, hydraulic rig)?  Design: ../PREREGISTRATION.md (fixed 11 Dec 2026).

Usage
  python pm08.py --prepare            # read raw data, build task arrays, SHA-256 manifest, job list
  python pm08.py --run [--procs 4]    # run all unfinished jobs (resumable; time guard)
  python pm08.py --analyse            # tables, tests, figures, SUMMARY.md
Environment
  PM08_ROOT   working dir (default: ./pm08_work)      results in $PM08_ROOT/results, cache in $PM08_ROOT/cache
  PM08_DATA   os.pathsep-separated dirs searched for the raw files (zips or extracted); then $PM08_ROOT/raw, /kaggle/input
  PM08_HOURS  stop starting new jobs after this many hours from PM08_T0 (default 11)
  PM08_SMOKE  1 = tiny smoke test (3 reps, 2 trials, 2 seeds in seed study, few rows); numbers meaningless
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, hashlib, io, json, sys, time, traceback, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("PM08_ROOT", "pm08_work")).resolve()
RES, CACHE = ROOT / "results", ROOT / "cache"
SMOKE = os.environ.get("PM08_SMOKE", "0") == "1"
T0 = float(os.environ.get("PM08_T0", time.time()))
HOURS = float(os.environ.get("PM08_HOURS", "11"))

# ---------------------------------------------------------------- fixed design constants (PREREGISTRATION.md)
N_REPS = 3 if SMOKE else 12
N_TRIALS = 2 if SMOKE else 15
SEED_STUDY_REPS = (0,) if SMOKE else (0, 1, 2)
SEED_STUDY_SEEDS = list(range(100, 102 if SMOKE else 110))
N_BG, B_FAITH, N_EXPL, N_EXPL_POS = (40, 6, 24, 12) if SMOKE else (100, 16, 128, 64)
N_RAND_ORDERS = 2 if SMOKE else 5
FAITH_MIN_DELTA = 0.05
MODELS = ["LR", "DT", "RF", "ET", "GBM", "MLP"]
SYN_TASKS = ["S1_any", "S2_HDF", "S3_PWF", "S4_OSF", "S5_TWF"]
REAL_TASKS = ["R1_metropt", "R2_cooler", "R3_valve", "R4_pump", "R5_accum"]
TASKS = SYN_TASKS + REAL_TASKS
AI4I_FEATS = ["type", "air_temp", "process_temp", "rpm", "torque", "tool_wear"]
GROUND_TRUTH = {"S2_HDF": ["air_temp", "process_temp", "rpm"], "S3_PWF": ["torque", "rpm"],
                "S4_OSF": ["tool_wear", "torque", "type"], "S5_TWF": ["tool_wear"]}
HYD_SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]
METRO_SIGNALS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current", "COMP", "DV_eletric",
                 "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
# MetroPT-3 failure reports (UCI page for dataset 791 / veloso2022metropt; same list as PM-03)
METRO_FAILURES = [("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
                  ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]
METRO_WIN_MIN, METRO_PRE_H, METRO_PURGE_H, METRO_MIN_SAMPLES = 10, 2, 6, 30
# expected SHA-256 of the UCI downloads (recorded 11 Dec 2026; see data/SOURCES.md)
SHA = {"ai4i2020.csv": "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e",
       "MetroPT3(AirCompressor).csv": None, "metropt3.zip": "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"}


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- raw data
def data_dirs():
    ds = [Path(p) for p in os.environ.get("PM08_DATA", "").split(os.pathsep) if p]
    return ds + [ROOT / "raw", Path("/kaggle/input")]


def find(name):
    for d in data_dirs():
        if not d.exists():
            continue
        hits = sorted(d.rglob(name))
        if hits:
            return hits[0]
    return None


def open_member(member, zips):
    """Return a binary file object for `member`, either extracted somewhere or inside one of the zips."""
    p = find(member)
    if p is not None:
        return open(p, "rb"), str(p)
    for zn in zips:
        z = find(zn)
        if z is None:
            continue
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n.split("/")[-1] == member:
                return zf.open(n), f"{z}!{n}"
    raise FileNotFoundError(f"{member} not found (searched {[str(d) for d in data_dirs()]} and zips {zips})")


def load_ai4i(manifest):
    f, src = open_member("ai4i2020.csv", ["ai4i2020.zip", "ai4i+2020+predictive+maintenance+dataset.zip"])
    raw = f.read(); f.close()
    h = hashlib.sha256(raw).hexdigest()
    manifest["ai4i2020.csv"] = {"source": src, "sha256": h, "expected": SHA["ai4i2020.csv"], "match": h == SHA["ai4i2020.csv"]}
    d = pd.read_csv(io.BytesIO(raw))
    X = np.column_stack([d["Type"].map({"L": 0, "M": 1, "H": 2}).to_numpy(), d["Air temperature [K]"], d["Process temperature [K]"],
                         d["Rotational speed [rpm]"], d["Torque [Nm]"], d["Tool wear [min]"]]).astype(np.float64)
    tw = d["Tool wear [min]"].to_numpy()
    groups = np.r_[0, np.cumsum(np.diff(tw) < 0)]
    ys = {"S1_any": d["Machine failure"], "S2_HDF": d["HDF"], "S3_PWF": d["PWF"], "S4_OSF": d["OSF"], "S5_TWF": d["TWF"]}
    manifest["ai4i_info"] = {"rows": len(d), "tool_episodes": int(groups.max() + 1), "positives": {k: int(v.sum()) for k, v in ys.items()}}
    return {t: dict(X=X, y=ys[t].to_numpy().astype(np.int8), groups=groups, feats=AI4I_FEATS) for t in SYN_TASKS}


def load_hydraulic(manifest):
    zips = ["hydraulic.zip", "condition+monitoring+of+hydraulic+systems.zip"]
    cols, feats, srcs = [], [], {}
    for s in HYD_SENSORS:
        f, src = open_member(f"{s}.txt", zips)
        rows = []
        for line in io.TextIOWrapper(f, encoding="ascii"):          # one cycle per line; streamed to keep RAM low
            v = np.array(line.split(), dtype=np.float64)
            rows.append((v.mean(), v.std()))
        f.close()
        a = np.array(rows)
        cols.append(a); feats += [f"{s}_mean", f"{s}_sd"]; srcs[s] = src
    f, src = open_member("profile.txt", zips)
    prof = np.loadtxt(f); f.close()
    X = np.hstack(cols)
    state = prof[:, :4]
    groups = np.r_[0, np.cumsum(np.any(np.diff(state, axis=0) != 0, axis=1))]
    ys = {"R2_cooler": prof[:, 0] == 3, "R3_valve": prof[:, 1] == 73, "R4_pump": prof[:, 2] == 2, "R5_accum": prof[:, 3] == 90}
    manifest["hydraulic_info"] = {"cycles": int(len(X)), "setting_episodes": int(groups.max() + 1), "source": srcs["PS1"],
                                  "positives": {k: int(v.sum()) for k, v in ys.items()}, "stable_flag_counts": {"0": int((prof[:, 4] == 0).sum()), "1": int((prof[:, 4] == 1).sum())}}
    return {t: dict(X=X, y=ys[t].astype(np.int8), groups=groups, feats=feats) for t in REAL_TASKS[1:]}


def load_metropt(manifest):
    f, src = open_member("MetroPT3(AirCompressor).csv", ["metropt3.zip", "metropt+3+dataset.zip"])
    w = METRO_WIN_MIN * 60_000_000_000
    agg = None
    nrows = 0
    for ch in pd.read_csv(f, chunksize=200_000, usecols=["timestamp"] + METRO_SIGNALS):
        nrows += len(ch)
        t = pd.to_datetime(ch["timestamp"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
        win = t // w
        v = ch[METRO_SIGNALS].to_numpy(np.float64)
        df = pd.DataFrame(np.hstack([v, v ** 2]), columns=[f"s{i}" for i in range(2 * len(METRO_SIGNALS))])
        df["win"] = win; df["n"] = 1
        g = df.groupby("win").sum()
        agg = g if agg is None else agg.add(g, fill_value=0)
    f.close()
    agg = agg[agg["n"] >= METRO_MIN_SAMPLES]
    n = agg["n"].to_numpy()[:, None]
    k = len(METRO_SIGNALS)
    s1 = agg[[f"s{i}" for i in range(k)]].to_numpy() / n
    s2 = agg[[f"s{i}" for i in range(k, 2 * k)]].to_numpy() / n
    sd = np.sqrt(np.maximum(s2 - s1 ** 2, 0))
    X = np.hstack([s1, sd])
    feats = [f"{s}_mean" for s in METRO_SIGNALS] + [f"{s}_sd" for s in METRO_SIGNALS]
    tstart = agg.index.to_numpy().astype(np.int64) * w           # window start, ns
    tend = tstart + w
    fails = np.array([(pd.Timestamp(a).value, pd.Timestamp(b).value) for a, b in METRO_FAILURES], dtype=np.int64)
    y = np.zeros(len(X), np.int8)
    for a, b in fails:
        y[(tend > a - METRO_PRE_H * 3600e9) & (tstart <= b)] = 1
    train_end = pd.Timestamp("2020-03-01").value
    cuts = [(fails[i][1] + fails[i + 1][0]) // 2 for i in range(len(fails) - 1)]
    blk = np.where(tstart < train_end, -1, np.searchsorted(np.array(cuts), tstart, side="right")).astype(np.int16)
    manifest["metropt_info"] = {"raw_rows": nrows, "windows": int(len(X)), "source": src, "positives": int(y.sum()),
                                "windows_per_block": {int(b): int((blk == b).sum()) for b in np.unique(blk)},
                                "positives_per_block": {int(b): int(y[blk == b].sum()) for b in np.unique(blk)}}
    return {"R1_metropt": dict(X=X, y=y, groups=blk, feats=feats, tstart=tstart)}


def prepare():
    (CACHE / "tasks").mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": SMOKE}
    tasks = {}
    for fn in (load_ai4i, load_hydraulic, load_metropt):
        t = time.time(); tasks.update(fn(manifest)); log(fn.__name__, f"{time.time() - t:.0f}s")
    # SHA-256 of every raw input file that was found (zips or extracted)
    for name in ["ai4i2020.zip", "ai4i+2020+predictive+maintenance+dataset.zip", "hydraulic.zip",
                 "condition+monitoring+of+hydraulic+systems.zip", "metropt3.zip", "metropt+3+dataset.zip",
                 "MetroPT3(AirCompressor).csv", "profile.txt"]:
        p = find(name)
        if p is not None:
            manifest.setdefault("files", {})[name] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
    for t, d in tasks.items():
        np.savez_compressed(CACHE / "tasks" / f"{t}.npz", X=d["X"], y=d["y"], groups=d["groups"], feats=np.array(d["feats"]))
        manifest.setdefault("tasks", {})[t] = {"n": int(len(d["y"])), "M": int(d["X"].shape[1]), "pos": int(d["y"].sum()),
                                                "groups": int(len(np.unique(d["groups"])))}
    splits = {t: [make_split(t, tasks[t], r) for r in range(N_REPS)] for t in TASKS}
    json.dump(splits, open(CACHE / "splits.json", "w"))
    summ = {t: [{k: (len(v) if isinstance(v, list) else v) for k, v in s.items()} for s in splits[t]] for t in TASKS}
    json.dump(summ, open(RES / "splits.json", "w"), indent=1)
    json.dump(manifest, open(RES / "data_manifest.json", "w"), indent=1)
    jobs = job_list()
    json.dump(jobs, open(RES / "jobs.json", "w"))
    log(f"prepared {len(tasks)} tasks, {len(jobs)} jobs")
    return manifest


# ---------------------------------------------------------------- splits (PREREGISTRATION.md §4)
def make_split(task, d, r):
    y, g = d["y"], d["groups"]
    if task == "R1_metropt":
        tblk = r // 3
        others = [b for b in range(4) if b != tblk]
        vblk = others[r % 3]
        ts = d["tstart"]
        purge = METRO_PURGE_H * 3600e9
        held = np.isin(g, [tblk, vblk])
        lo = {b: ts[g == b].min() for b in (tblk, vblk)}; hi = {b: ts[g == b].max() for b in (tblk, vblk)}
        near = np.zeros(len(y), bool)
        for b in (tblk, vblk):
            near |= (ts >= lo[b] - purge) & (ts <= hi[b] + purge)
        tr = np.where(~held & ~near)[0]
        va = np.where(g == vblk)[0]; te = np.where(g == tblk)[0]
        return {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist(), "redraws": 0, "test_block": tblk, "val_block": vblk}
    ug = np.unique(g)
    for k in range(200):
        rng = np.random.default_rng(r + 1000 * k)
        perm = rng.permutation(ug)
        n1, n2 = int(round(0.6 * len(ug))), int(round(0.8 * len(ug)))
        gtr, gva, gte = perm[:n1], perm[n1:n2], perm[n2:]
        tr, va, te = (np.where(np.isin(g, s))[0] for s in (gtr, gva, gte))
        if y[va].sum() >= 3 and y[te].sum() >= 3 and y[tr].sum() >= 3:
            return {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist(), "redraws": k}
    raise RuntimeError(f"no valid split for {task} rep {r}")


def job_list():
    jobs = []
    for variant, tasks in (("base", TASKS), ("k6", REAL_TASKS)):
        for t in tasks:
            for r in range(N_REPS):
                for m in MODELS:
                    jobs.append(f"{variant}__{t}__r{r:02d}__{m}")
    return jobs


# ---------------------------------------------------------------- models and search spaces (PREREGISTRATION.md §5-6)
def pick(rng, options):
    """Draw one option by index (np.random.Generator.choice would coerce mixed lists such as ["sqrt", 0.5] to strings)."""
    return options[int(rng.integers(len(options)))]


def loguni(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


SPACES = {
    "LR": lambda g: dict(C=loguni(g, 1e-3, 1e2), class_weight=pick(g, [None, "balanced"])),
    "DT": lambda g: dict(max_depth=pick(g, [2, 3, 4, 5, 6, 8, 10, 12, None]), min_samples_leaf=int(pick(g, [1, 2, 5, 10, 20, 50])),
                         criterion=str(pick(g, ["gini", "entropy"])), class_weight=pick(g, [None, "balanced"])),
    "RF": lambda g: dict(n_estimators=int(pick(g, [100, 200, 400])), max_depth=pick(g, [None, 4, 8, 16]),
                         min_samples_leaf=int(pick(g, [1, 2, 5, 10])), max_features=pick(g, ["sqrt", 0.5, 1.0]),
                         class_weight=pick(g, [None, "balanced", "balanced_subsample"])),
    "ET": lambda g: dict(n_estimators=int(pick(g, [100, 200, 400])), max_depth=pick(g, [None, 4, 8, 16]),
                         min_samples_leaf=int(pick(g, [1, 2, 5, 10])), max_features=pick(g, ["sqrt", 0.5, 1.0]),
                         class_weight=pick(g, [None, "balanced", "balanced_subsample"])),
    "GBM": lambda g: dict(n_estimators=int(pick(g, [100, 200, 400, 800])), learning_rate=loguni(g, 0.01, 0.3),
                          num_leaves=int(pick(g, [7, 15, 31, 63])), min_child_samples=int(pick(g, [5, 10, 20, 50])),
                          subsample=float(g.uniform(0.6, 1.0)), colsample_bytree=float(g.uniform(0.6, 1.0)),
                          reg_lambda=loguni(g, 1e-3, 10.0), balanced=bool(pick(g, [False, True]))),
    "MLP": lambda g: dict(hidden=[(32,), (64,), (64, 32), (128, 64)][int(g.integers(4))], alpha=loguni(g, 1e-5, 1e-1),
                          lr=loguni(g, 1e-4, 1e-2), batch=int(pick(g, [64, 128, 256])), oversample=bool(pick(g, [False, True]))),
}


def clean(cfg):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()}


class OversampledMLP:
    def __init__(self, cfg, seed):
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.cfg, self.seed = cfg, seed
        self.pipe = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=tuple(cfg["hidden"]), alpha=cfg["alpha"], learning_rate_init=cfg["lr"], batch_size=cfg["batch"],
            max_iter=300 if not SMOKE else 30, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=seed))

    def fit(self, X, y):
        if self.cfg["oversample"]:
            rng = np.random.default_rng(self.seed)
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            if 0 < len(pos) < len(neg):
                extra = rng.choice(pos, len(neg) - len(pos), replace=True)
                idx = rng.permutation(np.r_[np.arange(len(y)), extra])
                X, y = X[idx], y[idx]
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


def build(model, cfg, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    if model == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=3000))
    if model == "DT":
        return DecisionTreeClassifier(random_state=seed, **cfg)
    if model in ("RF", "ET"):
        cls = RandomForestClassifier if model == "RF" else ExtraTreesClassifier
        return cls(random_state=seed, n_jobs=1, **{**cfg, "n_estimators": cfg["n_estimators"] if not SMOKE else 20})
    if model == "GBM":
        import lightgbm as lgb
        c = dict(cfg); bal = c.pop("balanced")
        return lgb.LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, subsample_freq=1,
                                  **{**c, "n_estimators": c["n_estimators"] if not SMOKE else 30}, **({"is_unbalance": True} if bal else {}))
    if model == "MLP":
        return OversampledMLP(cfg, seed)
    raise ValueError(model)


def proba(m, X):
    return m.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- SHAP and faithfulness (PREREGISTRATION.md §7)
def shap_values(model_name, m, bg, Xe):
    import shap
    if model_name in ("DT", "RF", "ET", "GBM"):
        ex = shap.TreeExplainer(m, bg, feature_perturbation="interventional", model_output="probability")
        phi = np.asarray(ex.shap_values(Xe, check_additivity=False))
        if phi.ndim == 3:                       # (n, M, classes) or (classes, n, M)
            phi = phi[..., 1] if phi.shape[-1] == 2 else phi[1]
        ev = np.atleast_1d(ex.expected_value)
        ev = float(ev[1] if len(ev) == 2 else ev[0])
        kind = "tree-interventional"
    else:
        f = lambda X: proba(m, X)
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        M = Xe.shape[1]
        if M <= 10:
            ex = shap.ExactExplainer(f, masker); e = ex(Xe); kind = "exact"
        else:
            ex = shap.PermutationExplainer(f, masker, seed=0); e = ex(Xe, max_evals=10 * (2 * M + 1), silent=True); kind = "permutation-10"
        phi = np.asarray(e.values); ev = float(np.mean(np.atleast_1d(e.base_values)))
    fx = proba(m, Xe)
    add_err = np.abs(phi.sum(1) + ev - fx)
    return phi.astype(np.float32), ev, add_err, kind


def faith_curves(m, Xe, orders, bgB, f_empty, fx):
    """Deletion and insertion curves for per-row feature orders (n, M); removal = marginalise over bgB rows.
    Returns per-row AUCs over k/M in [0, 1] of
      raw  h_k = s (f_k - f_empty), s = sign(f(x) - f_empty)   [probability units; primary, bounded]
      norm g_k = (f_k - f_empty) / (f(x) - f_empty)           [secondary; unbounded when f(x) is near f_empty]"""
    n, M = Xe.shape
    B = len(bgB)
    dele = np.zeros((n, M + 1)); ins = np.zeros((n, M + 1))
    rank = np.empty_like(orders)
    rank[np.arange(n)[:, None], orders] = np.arange(M)[None, :]           # rank[i, j] = position of feature j
    for k in range(M + 1):
        top = rank < k                                                      # (n, M): features among the top-k
        for curve, keep_x in ((dele, ~top), (ins, top)):
            Z = np.where(keep_x[:, None, :], Xe[:, None, :], bgB[None, :, :]).reshape(n * B, M)
            curve[:, k] = proba(m, Z).reshape(n, B).mean(1)
    x = np.linspace(0, 1, M + 1)
    s = np.sign(fx - f_empty)[:, None]
    denom = (fx - f_empty)[:, None]
    auc = lambda c: np.trapezoid(c, x, axis=1)
    return {"del": auc(s * (dele - f_empty)), "ins": auc(s * (ins - f_empty)),
            "del_n": auc((dele - f_empty) / denom), "ins_n": auc((ins - f_empty) / denom)}


def faithfulness(m, Xe, phi, bg, pi_order, seed):
    rng = np.random.default_rng(seed)
    bgB = bg[rng.choice(len(bg), min(B_FAITH, len(bg)), replace=False)]
    f_empty = float(proba(m, bgB).mean())
    fx = proba(m, Xe)
    delta = np.abs(fx - f_empty)
    use = delta >= FAITH_MIN_DELTA
    out = {"n_rows_faith": int(use.sum()), "f_empty": f_empty}
    rows = {"delta": delta, "used": use}
    if use.sum() == 0:
        return out, rows
    Xu, phiu, fxu = Xe[use], phi[use], fx[use]
    sgn = np.sign(fxu - f_empty)[:, None]
    n, M = Xu.shape
    o_shap = np.argsort(-(phiu * sgn), axis=1, kind="stable")
    for name, c in (("shap", faith_curves(m, Xu, o_shap, bgB, f_empty, fxu)),
                    ("pi", faith_curves(m, Xu, np.tile(pi_order, (n, 1)), bgB, f_empty, fxu))):
        for k, v in c.items():
            rows[f"{k}_{name}"] = v
    rs = [faith_curves(m, Xu, np.argsort(rng.random((n, M)), axis=1), bgB, f_empty, fxu) for _ in range(N_RAND_ORDERS)]
    for k in rs[0]:
        rows[f"{k}_rand"] = np.mean([c[k] for c in rs], 0)
    Fr = lambda who, suf="": rows[f"ins{suf}_{who}"] - rows[f"del{suf}_{who}"]          # per-row F
    out.update(auc_del=float(rows["del_shap"].mean()), auc_ins=float(rows["ins_shap"].mean()),
               F_shap=float(Fr("shap").mean()), F_rand=float(Fr("rand").mean()), F_pi=float(Fr("pi").mean()))
    out["dF"] = out["F_shap"] - out["F_rand"]                                                  # primary (probability units)
    out["dF_pi"] = out["F_shap"] - out["F_pi"]
    out["dF_norm"] = float((Fr("shap", "_n") - Fr("rand", "_n")).mean())                       # secondary (normalised curves)
    out["dF_norm_median"] = float(np.median(Fr("shap", "_n") - Fr("rand", "_n")))
    return out, rows


# ---------------------------------------------------------------- one job
def metrics(y, p, thr):
    from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score, brier_score_loss
    yh = (p >= thr).astype(int)
    return {"ap": float(average_precision_score(y, p)), "roc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "f1": float(f1_score(y, yh, zero_division=0)), "bacc": float(balanced_accuracy_score(y, yh)),
            "brier": float(brier_score_loss(y, p)), "prevalence": float(y.mean())}


def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])]) if len(th) else 0.5


def perm_importance(m, X, y, n_repeats, seed):
    """Permutation importance = mean drop of AUPRC when one column is shuffled (breiman2001rf style; own code so that
    the MLP wrapper needs no scikit-learn estimator tags)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, proba(m, X))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(n_repeats):
            Z = X.copy(); Z[:, j] = Z[rng.permutation(len(Z)), j]
            out[j] += (base - average_precision_score(y, proba(m, Z))) / n_repeats
    return out


def stable_seed(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def run_job(jid):
    from sklearn.metrics import average_precision_score
    from sklearn.feature_selection import mutual_info_classif
    variant, task, rs, model = jid.split("__")
    r = int(rs[1:])
    d = np.load(CACHE / "tasks" / f"{task}.npz", allow_pickle=False)
    # round through float32: scikit-learn trees compare in float32, shap's TreeExplainer in float64; values that fall between
    # the two roundings of a split threshold would otherwise break SHAP additivity (seen in the smoke test, RF/ET)
    X, y, feats = d["X"].astype(np.float32).astype(np.float64), d["y"].astype(int), [str(f) for f in d["feats"]]
    sp = json.load(open(CACHE / "splits.json"))[task][r]
    tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    rec = {"job": jid, "variant": variant, "task": task, "rep": r, "model": model, "n_train": int(len(tr)), "n_val": int(len(va)),
           "n_test": int(len(te)), "pos_train": int(y[tr].sum()), "pos_val": int(y[va].sum()), "pos_test": int(y[te].sum())}
    if variant == "k6":
        mi = mutual_info_classif(X[tr], y[tr], random_state=r)
        sel = np.sort(np.argsort(-mi, kind="stable")[:6])
        X = X[:, sel]; feats = [feats[j] for j in sel]
    rec["feats"] = feats
    t0 = time.time()
    g = np.random.default_rng(stable_seed("tune", variant, task, r, model))
    trials, best = [], (-1, None, None)
    for k in range(N_TRIALS):
        cfg = clean(SPACES[model](g))
        try:
            mdl = build(model, cfg, r).fit(X[tr], y[tr])
            s = float(average_precision_score(y[va], proba(mdl, X[va])))
        except Exception as e:
            s, mdl = float("nan"), None
            trials.append({"trial": k, "cfg": cfg, "val_ap": s, "error": repr(e)[:200]}); continue
        trials.append({"trial": k, "cfg": cfg, "val_ap": s})
        if s > best[0]:
            best = (s, cfg, mdl)
    if best[2] is None:
        raise RuntimeError("all tuning trials failed: " + trials[0].get("error", ""))
    rec["tune_s"] = time.time() - t0
    rec["best_cfg"], rec["val_ap"], m = best[1], best[0], best[2]
    thr = best_threshold(y[va], proba(m, X[va]))
    rec.update({f"test_{k}": v for k, v in metrics(y[te], proba(m, X[te]), thr).items()})
    rec["threshold"] = thr
    # explanation rows and background (fixed per task x rep x variant; identical for all models)
    ge = np.random.default_rng(stable_seed("expl", variant, task, r))
    pos, neg = te[y[te] == 1], te[y[te] == 0]
    npos = min(N_EXPL_POS, len(pos))
    ei = np.r_[ge.choice(pos, npos, replace=False), ge.choice(neg, min(N_EXPL - npos, len(neg)), replace=False)]
    bi = ge.choice(tr, min(N_BG, len(tr)), replace=False)
    Xe, bg = X[ei], X[bi]
    t1 = time.time()
    phi, ev, add_err, kind = shap_values(model, m, bg, Xe)
    rec.update(shap_s=time.time() - t1, shap_kind=kind, expected_value=ev, add_err_max=float(add_err.max()),
               add_err_frac_gt_1e3=float((add_err > 1e-3).mean()))
    I = np.abs(phi).mean(0); I = I / max(I.sum(), 1e-12)
    rec["importance"] = I.tolist()
    # permutation importance on the validation part (global order for the F_PI comparison)
    t2 = time.time()
    pim = perm_importance(m, X[va], y[va], 2 if SMOKE else 5, r)
    pi_order = np.argsort(-pim, kind="stable")
    rec["perm_importance"] = pim.tolist()
    fo, frows = faithfulness(m, Xe, phi, bg, pi_order, stable_seed("faith", variant, task, r))
    rec.update(fo); rec["faith_s"] = time.time() - t2
    # seed study (same split, background, rows, explainer seed; model seeds 100..109)
    seed_phi, seed_ap = [], []
    if r in SEED_STUDY_REPS:
        t3 = time.time()
        for s in SEED_STUDY_SEEDS:
            ms = build(model, best[1], s).fit(X[tr], y[tr])
            p_s, _, _, _ = shap_values(model, ms, bg, Xe)
            seed_phi.append(p_s); seed_ap.append(float(average_precision_score(y[te], proba(ms, X[te]))))
        rec["seed_s"] = time.time() - t3
        rec["seed_ap"] = seed_ap
    rec["total_s"] = time.time() - t0
    for sub in ("runs", "tuning", "phi", "faith_rows"):
        (RES / sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RES / "phi" / f"{jid}.npz", phi=phi, rows=ei, bg=bi, seed_phi=np.array(seed_phi, np.float32))
    np.savez_compressed(RES / "faith_rows" / f"{jid}.npz", **{k: np.asarray(v) for k, v in frows.items()})
    json.dump(trials, open(RES / "tuning" / f"{jid}.json", "w"))
    json.dump(rec, open(RES / "runs" / f"{jid}.json.tmp", "w"))
    os.replace(RES / "runs" / f"{jid}.json.tmp", RES / "runs" / f"{jid}.json")
    return rec


def _work(jid):
    if (RES / "runs" / f"{jid}.json").exists():
        return jid, "skip", 0
    if time.time() - T0 > HOURS * 3600:
        return jid, "time", 0
    t = time.time()
    for attempt in (1, 2):
        try:
            run_job(jid)
            return jid, "ok", time.time() - t
        except Exception:
            err = traceback.format_exc()
            with open(RES / "errors.txt", "a", encoding="utf-8") as f:
                f.write(f"=== {jid} attempt {attempt}\n{err}\n")
    return jid, "failed", time.time() - t


def run_all(procs):
    jobs = json.load(open(RES / "jobs.json"))
    # cheap synthetic / hydraulic jobs first, so a time-guard stop leaves whole tasks done
    order = {t: i for i, t in enumerate(TASKS)}
    jobs.sort(key=lambda j: (j.split("__")[0] != "base", j.split("__")[1] == "R1_metropt", order[j.split("__")[1]], j))
    todo = [j for j in jobs if not (RES / "runs" / f"{j}.json").exists()]
    log(f"run: {len(jobs) - len(todo)} done, {len(todo)} to do, {procs} processes, guard {HOURS} h")
    st = {"ok": 0, "failed": 0, "time": 0, "skip": 0}
    last = time.time()
    if procs <= 1:
        it = map(_work, todo)
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn" if os.name == "nt" else "fork").Pool(procs, maxtasksperchild=20)
        it = pool.imap_unordered(_work, todo)
    for jid, s, dt in it:
        st[s] += 1
        if s == "failed":
            log("FAILED", jid)
        if time.time() - last > 300 or s == "failed":
            log(f"progress ok={st['ok']} failed={st['failed']} stopped-by-guard={st['time']} / {len(todo)}"); last = time.time()
    log(f"run finished: {st}")
    return st


# ---------------------------------------------------------------- analysis (PREREGISTRATION.md §8)
def kendall(a, b):
    from scipy.stats import kendalltau
    t = kendalltau(a, b, variant="b").statistic
    return 0.0 if np.isnan(t) else float(t)


def mean_pairwise_tau(V):
    """V: (k, M) importance vectors -> mean pairwise Kendall tau_b."""
    k = len(V)
    vals = [kendall(V[i], V[j]) for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(vals)) if vals else float("nan")


def topk_jaccard(V, k=3):
    S = [set(np.argsort(-v)[:k]) for v in V]
    vals = [len(S[i] & S[j]) / len(S[i] | S[j]) for i in range(len(S)) for j in range(i + 1, len(S))]
    return float(np.mean(vals)) if vals else float("nan")


def local_stability(P):
    """P: (seeds, n, M) signed phi -> mean over rows of mean pairwise Spearman across seeds."""
    from scipy.stats import spearmanr
    out = []
    for i in range(P.shape[1]):
        R = P[:, i, :]
        vals = []
        for a in range(len(R)):
            for b in range(a + 1, len(R)):
                c = spearmanr(R[a], R[b]).statistic
                vals.append(0.0 if np.isnan(c) else c)
        out.append(np.mean(vals))
    return float(np.mean(out))


def cliffs_delta(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float((a > b).mean() - (a < b).mean())


def boot_ci(stat, n_boot, level, rng):
    v = np.array([stat(rng) for _ in range(n_boot)])
    v = v[~np.isnan(v)]
    a = (1 - level) / 2
    return (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if len(v) else (float("nan"), float("nan"))


def bayes_signed_rank(x, y, rope, n_samples=5000, seed=0):
    """Bayesian signed-rank test (benavoli2014 / benavoli2017bayes), prior pseudo-observation at 0 with weight 1.
    Returns P(x < y - rope), P(rope), P(x > y + rope) for paired samples."""
    d = np.r_[0.0, np.asarray(x) - np.asarray(y)]
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.r_[1.0, np.ones(len(d) - 1)], n_samples)
    s = d[:, None] + d[None, :]
    L, R_ = (s < -2 * rope).astype(float), (s > 2 * rope).astype(float)
    pl = np.einsum("ki,ij,kj->k", W, L, W); pr = np.einsum("ki,ij,kj->k", W, R_, W); pz = 1 - pl - pr
    win = np.argmax(np.stack([pl, pz, pr]), 0)
    return [float((win == i).mean()) for i in range(3)]


def analyse():
    from scipy.stats import friedmanchisquare, spearmanr, mannwhitneyu
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [json.load(open(p)) for p in sorted(glob.glob(str(RES / "runs" / "*.json")))]
    if not runs:
        log("analyse: no runs"); return
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in runs])
    df.to_csv(RES / "runs.csv", index=False)
    nb = 300 if SMOKE else 10_000
    lv = 1 - 0.05 / 3
    rng = np.random.default_rng(0)
    lines = ["# PM-08 results summary", f"Runs: {len(df)} (smoke={SMOKE}). Design: PREREGISTRATION.md. "
             f"Bootstrap {nb}; transfer CIs at {lv:.4f} (Bonferroni over Q1-Q3).", ""]
    jobs = json.load(open(RES / "jobs.json"))
    missing = sorted(set(jobs) - set(df["job"]))
    lines += [f"Jobs: {len(jobs)}; finished {len(df)}; missing/failed {len(missing)}" + (f": {missing[:20]}" if missing else ""), ""]
    # ---- seed-study stability per job
    seedrows, seedT = [], {}
    for r in runs:
        jid = r["job"]
        z = np.load(RES / "phi" / f"{jid}.npz")
        P = z["seed_phi"]
        if P.size == 0:
            continue
        I = np.abs(P).mean(1); I = I / np.maximum(I.sum(1, keepdims=True), 1e-12)
        seedT[(r["variant"], r["task"], r["rep"], r["model"])] = np.array([[kendall(a, b) for b in I] for a in I])
        seedrows.append({"job": jid, "variant": r["variant"], "task": r["task"], "rep": r["rep"], "model": r["model"],
                         "S_seed": mean_pairwise_tau(I), "jacc3": topk_jaccard(I), "local": local_stability(P),
                         "seed_ap_sd": float(np.std(r["seed_ap"]))})
    ss = pd.DataFrame(seedrows)
    ss.to_csv(RES / "seedstudy.csv", index=False)
    # ---- resampling stability and GT recovery
    imp = {(r["variant"], r["task"], r["model"], r["rep"]): (np.array(r["importance"]), r["feats"]) for r in runs}
    srep = []
    for (v, t, m), g in df.groupby(["variant", "task", "model"]):
        V = [imp[(v, t, m, rr)][0] for rr in sorted(g["rep"]) if len(imp[(v, t, m, rr)][0]) == len(imp[(v, t, m, sorted(g["rep"])[0])][0])]
        srep.append({"variant": v, "task": t, "model": m, "S_rep": mean_pairwise_tau(np.array(V)) if v == "base" else float("nan")})
    srep = pd.DataFrame(srep)
    gt = []
    for r in runs:
        if r["task"] in GROUND_TRUTH and r["variant"] == "base":
            I, f = np.array(r["importance"]), r["feats"]
            G = GROUND_TRUTH[r["task"]]
            mask = np.isin(f, G)
            topk = set(np.array(f)[np.argsort(-I)[:len(G)]])
            gt.append({"job": r["job"], "task": r["task"], "model": r["model"], "rep": r["rep"], "GT_share": float(I[mask].sum()),
                       "GT_prec": len(topk & set(G)) / len(G), "dF": r.get("dF", np.nan)})
    gt = pd.DataFrame(gt)
    # ---- main table
    agg = []
    for (v, t, m), g in df.groupby(["variant", "task", "model"]):
        row = {"variant": v, "task": t, "model": m, "n": len(g)}
        for c in ("test_ap", "test_roc", "test_f1", "test_bacc", "test_brier", "dF", "dF_pi", "dF_norm", "dF_norm_median", "auc_del", "auc_ins",
                  "n_rows_faith", "tune_s", "total_s"):
            if c in g:
                x = g[c].to_numpy(float); x = x[~np.isnan(x)]
                row[c + "_mean"] = float(x.mean()) if len(x) else np.nan
                row[c + "_sd"] = float(x.std(ddof=1)) if len(x) > 1 else np.nan
                if c in ("test_ap", "dF") and len(x) > 1:
                    lo, hi = boot_ci(lambda rr, x=x: rr.choice(x, len(x)).mean(), min(nb, 2000), 0.95, rng)
                    row[c + "_lo"], row[c + "_hi"] = lo, hi
        if len(ss):
            q = ss[(ss.variant == v) & (ss.task == t) & (ss.model == m)]
            for c in ("S_seed", "jacc3", "local", "seed_ap_sd"):
                row[c] = float(q[c].mean()) if len(q) else np.nan
        q = srep[(srep.variant == v) & (srep.task == t) & (srep.model == m)]
        row["S_rep"] = float(q["S_rep"].iloc[0]) if len(q) else np.nan
        row["prevalence"] = float(g["test_prevalence"].mean())
        agg.append(row)
    tab = pd.DataFrame(agg)
    tab.to_csv(RES / "table_main.csv", index=False)
    show = tab[tab.variant == "base"].pivot(index="task", columns="model", values="test_ap_mean").reindex(index=TASKS, columns=MODELS)
    lines += ["## Test AUPRC (mean over repetitions), base variant", show.round(3).to_markdown(), ""]
    showf = tab[tab.variant == "base"].pivot(index="task", columns="model", values="dF_mean").reindex(index=TASKS, columns=MODELS)
    lines += ["## Faithfulness gain dF = F_shap - F_rand", showf.round(3).to_markdown(), ""]
    if len(ss):
        shows = tab[tab.variant == "base"].pivot(index="task", columns="model", values="S_seed").reindex(index=TASKS, columns=MODELS)
        lines += ["## Seed stability S_seed (mean pairwise Kendall tau_b of global |SHAP|)", shows.round(3).to_markdown(), ""]
    # ---- per-task Friedman / Nemenyi / Bayesian signed-rank
    fr_rows, bayes_rows = [], []
    try:
        import scikit_posthocs as sp
    except Exception:
        sp = None
    for v in ("base", "k6"):
        for t in (TASKS if v == "base" else REAL_TASKS):
            for q, rope in (("test_ap", 0.01), ("dF", 0.02)):
                W = df[(df.variant == v) & (df.task == t)].pivot(index="rep", columns="model", values=q).reindex(columns=MODELS).dropna()
                if len(W) < 2 or W.shape[1] < 3:
                    continue
                try:
                    p = friedmanchisquare(*[W[c] for c in MODELS]).pvalue
                except Exception:
                    p = np.nan
                ranks = W.rank(axis=1, ascending=False).mean()
                fr_rows.append({"variant": v, "task": t, "metric": q, "n_blocks": len(W), "friedman_p": p, **{f"rank_{c}": ranks[c] for c in MODELS}})
                if sp is not None and v == "base" and t in ("S1_any", "R1_metropt") and q == "test_ap":
                    try:
                        nem = sp.posthoc_nemenyi_friedman(W.to_numpy())
                        nem.index = nem.columns = MODELS
                        nem.to_csv(RES / f"table_nemenyi_{t}_{q}.csv")
                        plt.figure(figsize=(6, 2.2))
                        sp.critical_difference_diagram(ranks, nem)
                        plt.title(f"{t} {q}"); plt.tight_layout(); plt.savefig(RES / f"fig_cd_{t}_{q}.png", dpi=150); plt.close()
                    except Exception as e:
                        log("CD diagram failed", t, repr(e)[:120])
                best = W.mean().idxmax()
                for c in MODELS:
                    if c != best:
                        pl, pz, pr = bayes_signed_rank(W[best], W[c], rope)
                        bayes_rows.append({"variant": v, "task": t, "metric": q, "best": best, "other": c, "P_other_better": pl,
                                           "P_rope": pz, "P_best_better": pr})
    pd.DataFrame(fr_rows).to_csv(RES / "table_friedman.csv", index=False)
    pd.DataFrame(bayes_rows).to_csv(RES / "table_bayes_signed_rank.csv", index=False)
    # ---- transfer analysis (H1-H3) with bootstrap over repetitions (and seeds for S_seed)
    def rep_values(v, q):
        """dict task -> (reps x models) array of the per-repetition quantity."""
        out = {}
        for t in (TASKS if v == "base" else SYN_TASKS + REAL_TASKS):
            vv = "base" if t in SYN_TASKS else v
            if q == "S_seed":
                if not len(ss):
                    continue
                W = ss[(ss.variant == vv) & (ss.task == t)].pivot(index="rep", columns="model", values="S_seed")
            else:
                W = df[(df.variant == vv) & (df.task == t)].pivot(index="rep", columns="model", values=q)
            W = W.reindex(columns=MODELS).dropna()
            if len(W):
                out[t] = W.to_numpy(float)
                rep_ids[(v, q, t)] = (vv, W.index.to_list())
        return out

    rep_ids = {}

    def boot_vals(v, q, vals, rr):
        """One bootstrap replicate: repetitions resampled within each task; for S_seed the 10 seeds are also resampled
        within each split (pairs of identical draws are skipped) and S_seed is recomputed from the stored tau matrices."""
        out = {}
        for t, A in vals.items():
            idx = rr.choice(len(A), len(A))
            if q != "S_seed":
                out[t] = A[idx]; continue
            vv, reps = rep_ids[(v, q, t)]
            B = np.empty_like(A)
            for a, i in enumerate(idx):
                for j, m in enumerate(MODELS):
                    T = seedT[(vv, t, reps[i], m)]
                    sd = rr.choice(len(T), len(T))
                    S = T[sd[:, None], sd[None, :]]
                    ok = np.triu(sd[:, None] != sd[None, :], 1)
                    B[a, j] = S[ok].mean() if ok.any() else A[i, j]
            out[t] = B
        return out

    def ranks_of(A):
        from scipy.stats import rankdata
        return rankdata(-A.mean(0))                                       # rank 1 = best

    def transfer_stats(vals, syn, real, resample=None):
        R = {t: ranks_of(vals[t] if resample is None else vals[t][resample.choice(len(vals[t]), len(vals[t]))]) for t in vals}
        S_pool = np.mean([R[t] for t in syn if t in R], 0)
        hyd = [t for t in real if t != "R1_metropt" and t in R]
        if "R1_metropt" in R and hyd:
            R_pool = np.mean([R["R1_metropt"], np.mean([R[t] for t in hyd], 0)], 0)
        else:
            R_pool = np.mean([R[t] for t in real if t in R], 0)
        tSR = np.mean([kendall(R[a], R[b]) for a in syn for b in real if a in R and b in R])
        tRR = np.mean([kendall(R["R1_metropt"], R[b]) for b in hyd]) if "R1_metropt" in R and hyd else np.nan
        tSS = np.mean([kendall(R[a], R[b]) for i, a in enumerate(syn) for b in syn[i + 1:] if a in R and b in R])
        return {"tau_pooled": kendall(-S_pool, -R_pool), "tau_SR": tSR, "tau_RR": tRR, "tau_SS": tSS, "SR_minus_RR": tSR - tRR,
                "top1_syn": MODELS[int(np.argmin(S_pool))], "top1_real": MODELS[int(np.argmin(R_pool))]}

    tr_rows = []
    analyses = [("main", "base", SYN_TASKS, REAL_TASKS, "dataset-weighted"),
                ("S1_k6", "k6", SYN_TASKS, REAL_TASKS, "dataset-weighted"),
                ("S3_no_any", "base", SYN_TASKS[1:], REAL_TASKS, "dataset-weighted")]
    taus = {}
    for name, v, syn, real, _ in analyses:
        for q in ("test_ap", "dF", "S_seed"):
            vals = rep_values(v, q)
            if not any(t in vals for t in syn) or not any(t in vals for t in real):
                continue
            pt = transfer_stats(vals, syn, real)
            bs = [transfer_stats(boot_vals(v, q, vals, rng), syn, real) for _ in range(min(nb, 2000) if not SMOKE else 100)]
            row = {"analysis": name, "quantity": q, **pt}
            for k in ("tau_pooled", "tau_SR", "tau_RR", "tau_SS", "SR_minus_RR"):
                x = np.array([b[k] for b in bs], float); x = x[~np.isnan(x)]
                if len(x):
                    row[k + "_lo"], row[k + "_hi"] = float(np.quantile(x, (1 - lv) / 2)), float(np.quantile(x, 1 - (1 - lv) / 2))
            lo, hi = row.get("tau_pooled_lo", np.nan), row.get("tau_pooled_hi", np.nan)
            row["decision"] = "transfers" if lo > 0 else ("reverses" if hi < 0 else "no evidence of transfer")
            d_lo, d_hi = row.get("SR_minus_RR_lo", np.nan), row.get("SR_minus_RR_hi", np.nan)
            row["vs_real_to_real"] = ("worse than real-to-real" if d_hi < 0 else "better than real-to-real" if d_lo > 0
                                      else "not credibly different from real-to-real" if d_lo <= 0 <= d_hi else "n/a")
            tr_rows.append(row)
            if name == "main":
                taus[q] = {t: ranks_of(vals[t]) for t in vals}
    # S2: unweighted real pooling (point estimate only)
    for q in ("test_ap", "dF", "S_seed"):
        vals = rep_values("base", q)
        if vals:
            R = {t: ranks_of(vals[t]) for t in vals}
            S_pool = np.mean([R[t] for t in SYN_TASKS if t in R], 0); R_pool = np.mean([R[t] for t in REAL_TASKS if t in R], 0)
            tr_rows.append({"analysis": "S2_unweighted", "quantity": q, "tau_pooled": kendall(-S_pool, -R_pool)})
    trt = pd.DataFrame(tr_rows)
    trt.to_csv(RES / "table_transfer.csv", index=False)
    cols = [c for c in ["analysis", "quantity", "tau_pooled", "tau_pooled_lo", "tau_pooled_hi", "decision", "tau_SR", "tau_RR", "SR_minus_RR_lo",
                        "SR_minus_RR_hi", "vs_real_to_real", "top1_syn", "top1_real"] if c in trt]
    lines += ["## Transfer of rankings (H1 test_ap, H2 dF, H3 S_seed)", trt[cols].round(3).to_markdown(index=False), ""]
    # task x task tau heat maps
    for q, R in taus.items():
        ts = [t for t in TASKS if t in R]
        Mx = np.array([[kendall(R[a], R[b]) for b in ts] for a in ts])
        pd.DataFrame(Mx, index=ts, columns=ts).to_csv(RES / f"table_tau_matrix_{q}.csv")
        plt.figure(figsize=(6, 5)); plt.imshow(Mx, vmin=-1, vmax=1, cmap="RdBu_r"); plt.colorbar(label="Kendall tau_b")
        plt.xticks(range(len(ts)), ts, rotation=90, fontsize=7); plt.yticks(range(len(ts)), ts, fontsize=7)
        plt.title(f"rank agreement between tasks: {q}"); plt.tight_layout(); plt.savefig(RES / f"fig_tau_matrix_{q}.png", dpi=150); plt.close()
    # ---- selection regret (Q1)
    vals = rep_values("base", "test_ap")
    reg = []
    if all(t in vals for t in ["R1_metropt"]) and any(t in vals for t in SYN_TASKS):
        S_pool = np.mean([ranks_of(vals[t]) for t in SYN_TASKS if t in vals], 0)
        pick_syn = int(np.argmin(S_pool))
        hyd = [t for t in REAL_TASKS[1:] if t in vals]
        for t in REAL_TASKS:
            if t not in vals:
                continue
            A = vals[t]
            other = ranks_of(vals["R1_metropt"]) if t != "R1_metropt" else np.mean([ranks_of(vals[h]) for h in hyd], 0)
            pick_real = int(np.argmin(other))
            f = lambda A, p: (A.mean(0).max() - A.mean(0)[p]) / A.mean(0).max()
            bs = [f(A[rng.choice(len(A), len(A))], pick_syn) for _ in range(min(nb, 2000))]
            reg.append({"task": t, "picked_by_synthetic": MODELS[pick_syn], "regret_syn": f(A, pick_syn),
                        "regret_syn_lo": float(np.quantile(bs, 0.025)), "regret_syn_hi": float(np.quantile(bs, 0.975)),
                        "picked_by_other_real": MODELS[pick_real], "regret_other_real": f(A, pick_real), "best": MODELS[int(np.argmax(A.mean(0)))]})
    reg = pd.DataFrame(reg); reg.to_csv(RES / "table_regret.csv", index=False)
    if len(reg):
        lines += ["## Selection regret on real tasks (relative AUPRC loss)", reg.round(3).to_markdown(index=False), ""]
    # ---- level shift (H4) and proxy validity (H5)
    lvl = []
    for v in ("base", "k6"):
        for q in ("dF", "S_seed"):
            src = ss if q == "S_seed" else df
            if not len(src):
                continue
            ps = []
            for m in MODELS:
                a = src[(src.variant == "base") & (src.task.isin(SYN_TASKS)) & (src.model == m)][q].dropna().to_numpy()
                b = src[(src.variant == v) & (src.task.isin(REAL_TASKS)) & (src.model == m)][q].dropna().to_numpy()
                if len(a) < 2 or len(b) < 2:
                    continue
                bs = [cliffs_delta(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(min(nb, 2000))]
                p = mannwhitneyu(a, b).pvalue
                lvl.append({"real_variant": v, "quantity": q, "model": m, "syn_mean": a.mean(), "real_mean": b.mean(), "cliffs_delta": cliffs_delta(a, b),
                            "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)), "p": p})
                ps.append(len(lvl) - 1)
            if ps:   # Holm over the 6 models
                order = sorted(ps, key=lambda i: lvl[i]["p"])
                run = 0
                for k, i in enumerate(order):
                    run = max(run, min(1, (len(order) - k) * lvl[i]["p"])); lvl[i]["p_holm"] = run
    lvl = pd.DataFrame(lvl); lvl.to_csv(RES / "table_level_shift.csv", index=False)
    if len(lvl):
        lines += ["## Level shift synthetic vs real (H4; Cliff's delta > 0 = higher on synthetic)", lvl.round(3).to_markdown(index=False), ""]
    if len(gt):
        g2 = gt.dropna(subset=["dF"])
        h5 = []
        for name, gg in [("all", g2)] + [(m, g2[g2.model == m]) for m in MODELS]:
            if len(gg) > 3:
                rho = spearmanr(gg["dF"], gg["GT_share"]).statistic
                bs = []
                for _ in range(min(nb, 2000)):
                    s = gg.sample(len(gg), replace=True, random_state=int(rng.integers(1 << 30)))
                    bs.append(spearmanr(s["dF"], s["GT_share"]).statistic)
                bs = np.array(bs); bs = bs[~np.isnan(bs)]
                h5.append({"group": name, "n": len(gg), "spearman_dF_GTshare": rho, "lo": np.quantile(bs, 0.025) if len(bs) else np.nan,
                           "hi": np.quantile(bs, 0.975) if len(bs) else np.nan, "GT_share_mean": gg["GT_share"].mean(), "GT_prec_mean": gg["GT_prec"].mean()})
        gt.to_csv(RES / "table_gt_recovery_runs.csv", index=False)
        h5 = pd.DataFrame(h5); h5.to_csv(RES / "table_h5_proxy_validity.csv", index=False)
        lines += ["## Proxy validity on AI4I modes (H5)", h5.round(3).to_markdown(index=False), ""]
    # ---- S4: faithfulness threshold 0.10
    s4 = []
    for r in runs:
        p = RES / "faith_rows" / f"{r['job']}.npz"
        z = np.load(p)
        if "del_shap" not in z:
            continue
        dl = z["delta"][z["used"]]
        k = dl >= 0.10
        if k.sum():
            s4.append({"job": r["job"], "variant": r["variant"], "task": r["task"], "model": r["model"], "rep": r["rep"],
                       "dF_010": float(np.mean((z["ins_shap"] - z["del_shap"])[k] - (z["ins_rand"] - z["del_rand"])[k])), "n": int(k.sum())})
    pd.DataFrame(s4).to_csv(RES / "table_s4_faith_threshold010.csv", index=False)
    # ---- compute
    comp = df.groupby(["variant", "task", "model"])[["tune_s", "shap_s", "faith_s", "total_s"]].mean().round(2)
    comp.to_csv(RES / "table_compute.csv")
    addbad = df[df["add_err_frac_gt_1e3"] > 0.05][["job", "shap_kind", "add_err_max", "add_err_frac_gt_1e3"]]
    lines += ["## SHAP additivity check (rows with error > 1e-3 on > 5 % of rows)", addbad.to_markdown(index=False) if len(addbad) else "none", ""]
    lines += [f"Total job seconds: {df['total_s'].sum():.0f}"]
    open(RES / "SUMMARY.md", "w", encoding="utf-8").write("\n".join(lines))
    log("analysis written:", RES / "SUMMARY.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyse", action="store_true"); ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only", default="", help="comma-separated job-id substrings (debug)")
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.run:
        if a.only:
            jobs = json.load(open(RES / "jobs.json"))
            keep = [j for j in jobs if any(s in j for s in a.only.split(","))]
            for j in keep:
                print(_work(j), flush=True)
        else:
            run_all(a.procs)
    if a.analyse:
        analyse()
