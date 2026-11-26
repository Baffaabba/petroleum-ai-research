# %% [markdown]
# # Proposal B: Early warning of failures in offshore oil wells
#
# **Thesis notebook.** Data: Petrobras 3W Dataset 2.0.0 (CC BY 4.0).
#
# This notebook does the full study pipeline:
#
# 1. Load and audit the data (event types, real vs simulated vs hand-drawn, missing sensors).
# 2. Turn the 1-second recordings into 1-minute rows and build features that work across wells.
# 3. Train and test with whole wells held out, so the model is always tested on wells it never saw.
# 4. Experiment 1: does adding simulated and hand-drawn examples help on real wells?
# 5. Experiment 2: which event type is it (diagnosis)?
# 6. Experiment 3: early warning. How often is the alarm raised during the early (transient) phase,
#    how long after the event starts, and how many false alarms per day on normal wells?
# 7. Which sensors drive the alarm (permutation importance).
# 8. Optional: pretrained time series model (Chronos). Needs a GPU and internet, so it is off by default.
#
# **Get the data first** (about 3 to 4 GB):
#
# ```
# git clone https://github.com/petrobras/3W.git data/3W
# ```
#
# Then set `THREEW_DIR` below to the `dataset` folder inside it.

# %%
import os, time, configparser, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
THREEW_DIR = Path(os.environ.get("THREEW_DIR", "../data/3W/dataset"))
OUT = Path(os.environ.get("OUT_DIR", "../results/B"))
OUT.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get("QUICK", "0") == "1"   # QUICK=1 uses a small sample for a fast test run
STEP = "1min"            # one row per minute
BASELINE_MIN = 30        # first 30 minutes of each recording are used as its baseline
N_FOLDS = 5
MAX_TRAIN_ROWS = 400_000 # cap per fold to keep training fast on a laptop
SEED = 0
rng = np.random.default_rng(SEED)
print("Data folder:", THREEW_DIR.resolve(), "| quick run:", QUICK)

# %% [markdown]
# ## 1. Event names and file list

# %%
cfg = configparser.RawConfigParser()
cfg.read(THREEW_DIR / "dataset.ini")
names = [n.strip() for n in cfg["EVENTS"]["NAMES"].split(",")]
EVENT_NAMES = {int(cfg[n]["LABEL"]): cfg[n]["DESCRIPTION"] for n in names}
VARS = [k.upper() for k in cfg["PARQUET_FILE_PROPERTIES"].keys() if k not in ("timestamp", "class", "state")]
print(EVENT_NAMES)

def list_files(root):
    rows = []
    for p in sorted(root.glob("[0-9]/*.parquet")):
        stem = p.stem
        src = "real" if stem.startswith("WELL") else ("simulated" if stem.startswith("SIMULATED") else "drawn")
        rows.append(dict(path=str(p), event=int(p.parent.name), source=src,
                         well=stem.split("_")[0], instance=f"{p.parent.name}/{stem}"))
    return pd.DataFrame(rows)

files = list_files(THREEW_DIR)
if QUICK:
    files = files.groupby(["event", "source"]).head(6)
audit = files.pivot_table(index="event", columns="source", values="path", aggfunc="count", fill_value=0)
audit.index = [f"{i} {EVENT_NAMES[i]}" for i in audit.index]
audit.to_csv(OUT / "file_counts.csv")
audit

# %% [markdown]
# ## 2. Load, resample to 1 minute, build features
#
# Absolute pressures differ a lot from well to well, so a model trained on raw values does not
# carry over to new wells. Each sensor is therefore also described by its change from the
# recording's own first 30 minutes, its 5-minute change and its 15-minute variability.
# Labels: `class` 0 = normal, 1 to 9 = event (steady phase), 101 to 109 = early (transient) phase.

# %%
def load_instance(path):
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    df.columns = [c.upper() if c not in ("class", "state") else c for c in df.columns]
    num = df[[v for v in VARS if v in df.columns]].astype("float64")
    num = num.where(num.abs() < 1e12)                       # drop broken sentinel values
    m = num.resample(STEP).mean()
    lab = df["class"].astype("float64").resample(STEP).last()
    m["class"] = lab
    return m

def make_features(m):
    feats = {}
    base = m.iloc[:BASELINE_MIN]
    for v in VARS:
        if v not in m or m[v].isna().all():
            continue
        x = m[v]
        b = base[v].mean() if base[v].notna().any() else x.dropna().iloc[0]
        scale = abs(b) + 1.0
        feats[f"{v}__rel"] = (x - b) / scale
        feats[f"{v}__d5"] = x.diff(5) / scale
        feats[f"{v}__sd15"] = x.rolling(15, min_periods=5).std() / scale
        feats[f"{v}__raw"] = x
    f = pd.DataFrame(feats, index=m.index).astype("float32")
    f["class"] = m["class"]
    f["minute"] = np.arange(len(f), dtype="int32")
    return f

cache = OUT / ("features_quick.parquet" if QUICK else "features.parquet")
if cache.exists():
    data = pd.read_parquet(cache)
else:
    t0, parts = time.time(), []
    for i, r in enumerate(files.itertuples()):
        f = make_features(load_instance(r.path))
        f["event"], f["source"], f["well"], f["instance"] = r.event, r.source, r.well, r.instance
        parts.append(f.reset_index(drop=True))
        if i % 200 == 0:
            print(f"{i}/{len(files)} files, {time.time()-t0:.0f} s")
    data = pd.concat(parts, ignore_index=True)
    for c in ("source", "well", "instance"):
        data[c] = data[c].astype("category")
    data.to_parquet(cache)
data = data[data["class"].notna()].copy()
data["y_detect"] = (data["class"] > 0).astype("int8")
data["y_type"] = (data["class"] % 100).astype("int8")
data["phase"] = np.select([data["class"] == 0, data["class"] > 100], ["normal", "transient"], "steady")
print(data.shape)

# %% [markdown]
# ### Data audit: hours of data and missing sensors

# %%
hours = data.groupby(["event", "source"], observed=True).size().unstack(fill_value=0) / 60
hours.index = [f"{i} {EVENT_NAMES[i]}" for i in hours.index]
hours.round(1).to_csv(OUT / "hours_by_event_source.csv")
ax = hours.plot.barh(stacked=True, figsize=(8, 5))
ax.set_xlabel("hours of labelled data"); ax.set_title("3W 2.0: data by event type and source")
plt.tight_layout(); plt.savefig(OUT / "fig_hours.png", dpi=150); plt.show()

real = data[data.source == "real"]
raw_cols = [c for c in data.columns if c.endswith("__raw")]
miss = real.groupby("well", observed=True)[raw_cols].apply(lambda g: g.isna().mean())
present = (miss < 0.5).mean().sort_values(ascending=False)
present.index = [c.replace("__raw", "") for c in present.index]
present.round(2).to_csv(OUT / "sensor_presence_real_wells.csv")
print("Share of real wells where each sensor is mostly present:")
present.round(2)

# %% [markdown]
# Keep only sensors that are present in at least 20% of real wells. The model handles the remaining
# gaps itself (HistGradientBoosting accepts missing values).

# %%
keep_vars = present[present >= 0.2].index.tolist()
FEATS = [c for c in data.columns if "__" in c and c.split("__")[0] in keep_vars]
print(len(keep_vars), "sensors kept:", keep_vars)
print(len(FEATS), "features")

# %% [markdown]
# ## 3. Hold out whole wells
#
# Real wells are split into 5 groups. Each fold trains on 4 groups and tests on the 5th.
# Simulated and hand-drawn examples are never used for testing.

# %%
wells = np.array(sorted(real.well.unique()))
folds = list(GroupKFold(n_splits=N_FOLDS).split(wells, groups=wells))
fold_test_wells = [set(wells[te]) for _, te in folds]
print([len(w) for w in fold_test_wells], "test wells per fold")

def sample(df, n):
    return df if len(df) <= n else df.sample(n, random_state=SEED)

def model():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                          class_weight="balanced", random_state=SEED)

def train_test(target, use_extra, rows_filter=None):
    """Returns out-of-fold predictions on real wells. Each fold is saved, so a stopped run can resume."""
    preds = []
    ckpt_dir = OUT / ("checkpoints_quick" if QUICK else "checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    for k, test_w in enumerate(fold_test_wells):
        ckpt = ckpt_dir / f"{target}_{'extra' if use_extra else 'real'}_fold{k}.parquet"
        if ckpt.exists() and k < len(fold_test_wells) - 1:
            preds.append(pd.read_parquet(ckpt))
            continue
        tr = data[(data.source == "real") & (~data.well.isin(test_w))]
        if use_extra:
            extra = data[data.source != "real"]
            if rows_filter is not None:
                extra = extra[rows_filter(extra)]
            tr = pd.concat([sample(tr, MAX_TRAIN_ROWS), sample(extra, MAX_TRAIN_ROWS // 2)])
        te = data[(data.source == "real") & (data.well.isin(test_w))]
        if rows_filter is not None:
            tr, te = tr[rows_filter(tr)], te[rows_filter(te)]
        tr = sample(tr, int(MAX_TRAIN_ROWS * 1.5) if use_extra else MAX_TRAIN_ROWS)
        m = model().fit(tr[FEATS], tr[target])
        p = te[["instance", "well", "event", "class", "phase", "minute", target]].copy()
        p["pred"] = m.predict(te[FEATS])
        if target == "y_detect":
            p["prob"] = m.predict_proba(te[FEATS])[:, 1]
        p["fold"] = k
        p.to_parquet(ckpt)
        preds.append(p)
        last_model, last_te = m, te
    return pd.concat(preds), last_model, last_te

# %% [markdown]
# ## 4. Experiment 1: detection (normal vs event), with and without simulated data

# %%
res = {}
for use_extra in (False, True):
    t0 = time.time()
    p, m_det, te_last = train_test("y_detect", use_extra)
    key = "real + simulated + drawn" if use_extra else "real only"
    res[key] = p
    print(f"{key}: done in {time.time()-t0:.0f} s")

rows = []
for key, p in res.items():
    for k, g in p.groupby("fold"):
        rows.append(dict(training=key, fold=k,
                         f1=f1_score(g.y_detect, g.pred), precision=precision_score(g.y_detect, g.pred, zero_division=0),
                         recall=recall_score(g.y_detect, g.pred),
                         recall_transient=g.loc[g.phase == "transient", "pred"].mean(),
                         recall_steady=g.loc[g.phase == "steady", "pred"].mean()))
exp1 = pd.DataFrame(rows)
summary1 = exp1.groupby("training").agg(["mean", "std"]).drop(columns="fold").round(3)
summary1.to_csv(OUT / "exp1_detection_summary.csv")
summary1

# %% [markdown]
# Recall by event type and phase (pooled over folds):

# %%
by_type = []
for key, p in res.items():
    ev = p[p.y_detect == 1].groupby(["event", "phase"]).pred.mean().unstack()
    ev.columns = [f"{key} | {c}" for c in ev.columns]
    by_type.append(ev)
by_type = pd.concat(by_type, axis=1).round(2)
by_type.index = [f"{i} {EVENT_NAMES[i]}" for i in by_type.index]
by_type.to_csv(OUT / "exp1_recall_by_event.csv")
by_type

# %%
fig, ax = plt.subplots(figsize=(7, 4))
plot = exp1.groupby("training")[["f1", "recall_transient", "recall_steady"]].mean()
plot.T.plot.bar(ax=ax, rot=0)
ax.set_ylim(0, 1); ax.set_ylabel("score (mean over 5 folds)")
ax.set_title("Detection on unseen real wells")
plt.tight_layout(); plt.savefig(OUT / "fig_exp1.png", dpi=150); plt.show()

# %% [markdown]
# ## 5. Experiment 2: diagnosis (which event type), on event rows only

# %%
diag = {}
for use_extra in (False, True):
    key = "real + simulated + drawn" if use_extra else "real only"
    p, _, _ = train_test("y_type", use_extra, rows_filter=lambda d: d.y_detect == 1)
    diag[key] = p
rows = [dict(training=k, macro_f1=f1_score(p.y_type, p.pred, average="macro"),
             weighted_f1=f1_score(p.y_type, p.pred, average="weighted")) for k, p in diag.items()]
exp2 = pd.DataFrame(rows).round(3)
exp2.to_csv(OUT / "exp2_diagnosis_summary.csv", index=False)
best_key = exp2.sort_values("macro_f1").training.iloc[-1]
print(classification_report(diag[best_key].y_type, diag[best_key].pred, zero_division=0))
exp2

# %% [markdown]
# ## 6. Experiment 3: early warning at recording level
#
# An alarm is raised when the event probability is above the threshold for 3 minutes in a row.
# For each real event recording we measure:
#
# - **caught early**: the first alarm falls in the transient (early) phase. Only counted for recordings
#   that have an early phase (severe slugging and flow instability have none),
# - **delay**: minutes from the start of the event to the first alarm,
# - **false alarms per day**: alarms raised during normal operation.

# %%
def alarms(prob, thr, k=3):
    above = (prob >= thr).astype(int)
    run = above.groupby((above == 0).cumsum()).cumsum()
    return run >= k

def early_warning(p, thr):
    out, fa_minutes, fa_events = [], 0, 0
    for inst, g in p.sort_values("minute").groupby("instance", observed=True):
        a = alarms(g.prob.reset_index(drop=True), thr).values
        normal = (g.y_detect.values == 0)
        starts = np.flatnonzero(a & ~np.r_[False, a[:-1]])
        fa_events += int(sum(normal[s] for s in starts))
        fa_minutes += int(normal.sum())
        ev_idx = np.flatnonzero(~normal)
        if len(ev_idx) == 0:
            continue
        onset = ev_idx[0]
        hit = np.flatnonzero(a[onset:])
        first = onset + hit[0] if len(hit) else None
        out.append(dict(instance=inst, event=int(g.event.iloc[0]), detected=first is not None,
                        has_early_phase=bool((g["class"] > 100).any()),
                        caught_early=bool(first is not None and g["class"].values[first] > 100),
                        delay_min=(first - onset) if first is not None else np.nan))
    ew = pd.DataFrame(out)
    return ew, fa_events / max(fa_minutes / 1440, 1e-9)

best_det = max(res, key=lambda k: exp1[exp1.training == k].f1.mean())
rows = []
for thr in (0.5, 0.7, 0.9):
    ew, fa_day = early_warning(res[best_det], thr)
    rows.append(dict(threshold=thr, recordings=len(ew), detected=ew.detected.mean(),
                     caught_early_where_possible=ew[ew.has_early_phase].caught_early.mean(),
                     median_delay_min=ew.delay_min.median(),
                     false_alarms_per_day=fa_day))
exp3 = pd.DataFrame(rows).round(3)
exp3.to_csv(OUT / "exp3_early_warning.csv", index=False)
print("Training set used:", best_det)
exp3

# %%
ew, _ = early_warning(res[best_det], 0.7)
per_event = ew.groupby("event").agg(recordings=("instance", "count"), detected=("detected", "mean"),
                                    caught_early=("caught_early", "mean"), median_delay_min=("delay_min", "median")).round(2)
per_event.index = [f"{i} {EVENT_NAMES[i]}" for i in per_event.index]
per_event.to_csv(OUT / "exp3_by_event.csv")
per_event

# %% [markdown]
# ## 7. Which sensors drive the alarm
#
# Permutation importance on held-out wells: how much the F1 score drops when one feature is shuffled.

# %%
imp_sample = te_last.sample(min(20_000, len(te_last)), random_state=SEED)
pi = permutation_importance(m_det, imp_sample[FEATS], imp_sample["y_detect"], scoring="f1",
                            n_repeats=3, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False).head(15)
imp.to_csv(OUT / "feature_importance.csv")
ax = imp[::-1].plot.barh(figsize=(7, 5))
ax.set_xlabel("drop in F1 when shuffled"); ax.set_title("Top 15 features (last fold)")
plt.tight_layout(); plt.savefig(OUT / "fig_importance.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Optional: pretrained time series model (Chronos)
#
# Off by default. Needs a GPU (for example Google Colab) and internet access to Hugging Face.
# Install with `pip install chronos-forecasting torch`. Each 1-minute window of each sensor is turned
# into an embedding by Chronos, the embeddings are averaged, and the same classifier is trained on them.
# Compare its F1 on held-out wells with Experiment 1.

# %%
RUN_PRETRAINED = os.environ.get("RUN_PRETRAINED", "0") == "1"
if RUN_PRETRAINED:
    import torch
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small",
                                           device_map="cuda" if torch.cuda.is_available() else "cpu",
                                           torch_dtype=torch.float32)
    WIN = 60  # minutes of history per window
    def embed_windows(df, sensor_cols, step=10):
        X, idx = [], []
        for inst, g in df.groupby("instance", observed=True):
            g = g.sort_values("minute")
            for end in range(WIN, len(g), step):
                w = g.iloc[end - WIN:end]
                vecs = []
                for c in sensor_cols:
                    series = torch.tensor(w[c].ffill().fillna(0).values, dtype=torch.float32)[None]
                    emb, _ = pipe.embed(series)
                    vecs.append(emb[0].mean(0).float().cpu().numpy())
                X.append(np.concatenate(vecs)); idx.append(w.index[-1])
        return np.vstack(X), idx
    sensor_cols = [f"{v}__rel" for v in keep_vars][:6]
    # Example: one fold
    test_w = fold_test_wells[0]
    tr = data[(data.source == "real") & (~data.well.isin(test_w))]
    te = data[(data.source == "real") & (data.well.isin(test_w))]
    Xtr, itr = embed_windows(tr, sensor_cols); Xte, ite = embed_windows(te, sensor_cols)
    clf = model().fit(Xtr, data.loc[itr, "y_detect"])
    print("Chronos F1 (fold 0):", f1_score(data.loc[ite, "y_detect"], clf.predict(Xte)))
else:
    print("Pretrained model step skipped (set RUN_PRETRAINED=1 on a GPU machine).")

# %% [markdown]
# ## 9. Results saved
#
# All tables and figures are in `results/B/`. Main numbers for the thesis:

# %%
print("Experiment 1 (detection):"); print(summary1)
print("\nExperiment 2 (diagnosis):"); print(exp2)
print("\nExperiment 3 (early warning):"); print(exp3)
