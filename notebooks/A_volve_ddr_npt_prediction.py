# %% [markdown]
# # Proposal A: Predicting drilling trouble (NPT) from daily drilling reports and real-time data
#
# **Journal paper 1 notebook.** Data: Equinor Volve field (Equinor Open Data Licence).
#
# Pipeline:
#
# 1. Read the 1,759 daily drilling reports (WITSML `drillReport` XML) into a table of activities.
# 2. Label each activity as NPT or not, first with clear rules, then (optional) with an LLM,
#    and measure how well the two agree.
# 3. Build one row per wellbore per day, with the target "NPT of more than 1 hour on the NEXT day".
# 4. Add daily summaries of the real-time drilling sensors (WITSML `log` XML).
# 5. Compare three models with wellbores held out: text only, sensors and numbers only, and both.
# 6. Show which words and signals drive the warning.
# 7. A check on REAL Volve sensor data and rig-floor messages for well F-1 C (runs now, no download needed).
#
# **Get the data.** The daily drilling reports (about 21 MB, 1,759 XML files) are free through the
# Equinor Volve listing on the Databricks Marketplace (provider `equinorasa`, share
# `equinoropendata_volve`), folder `Well_technical_data/Daily Drilling Report - XML Version`.
# The real-time logs are in the folder `WITSML Realtime drilling data`. They can also be downloaded
# from the Equinor Volve data village after registering. Put them here:
#
# ```
# data/volve/ddr_xml/        <- the 1,759 report XML files
# data/volve/realtime/       <- the real-time WITSML folders (optional, for step 4)
# ```
#
# If the folders are missing, the notebook runs on a small **synthetic** set of reports so you can
# check that the code works. Synthetic results mean nothing and must not be reported.

# %%
import os, re, json, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lxml import etree
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, average_precision_score, cohen_kappa_score
from sklearn.inspection import permutation_importance
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")
DDR_DIR = Path(os.environ.get("VOLVE_DDR_DIR", "../data/volve/ddr_xml"))
RT_DIR = Path(os.environ.get("VOLVE_RT_DIR", "../data/volve/realtime"))
DEMO_DIR = Path(os.environ.get("VOLVE_DEMO_DIR", "../data/volve_demo"))  # real F-1C sample, see section 7
OUT = Path(os.environ.get("OUT_DIR", "../results/A")); OUT.mkdir(parents=True, exist_ok=True)
NS = {"w": "http://www.witsml.org/schemas/1series"}
SEED = 0
SYNTHETIC = not (DDR_DIR.exists() and any(DDR_DIR.glob("*.xml")))
print("Real reports found" if not SYNTHETIC else "No real reports found: using SYNTHETIC test reports")

# %% [markdown]
# ## 0. Synthetic test reports (only used when the real data is missing)
#
# These files copy the WITSML 1.4.1 `drillReport` structure so every step below can be tested.
# They are made up. Do not report any number computed from them.

# %%
def make_synthetic_ddrs(folder, n_wells=8, days=25):
    folder.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(SEED)
    ok = ["drilling -- drill", "drilling -- trip", "drilling -- circulating conditioning", "drilling -- casing"]
    bad = [("interruption -- repair", "Repair top drive, leaking wash pipe"),
           ("interruption -- wait", "Wait on weather, crane operations stopped"),
           ("interruption -- fish", "Stuck pipe, work pipe free and jar"),
           ("interruption -- other", "Pack off while drilling, losses to formation")]
    warn_words = ["tight hole observed", "high torque", "overpull", "partial losses", "erratic pump pressure"]
    for w in range(n_wells):
        wb, md, spud = f"NO 15/9-F-{w+1}", 200.0, pd.Timestamp("2014-01-01") + pd.Timedelta(days=40 * w)
        trouble_next = False
        for d in range(days):
            day = spud + pd.Timedelta(days=d)
            acts, t = [], day
            trouble_today, trouble_next = trouble_next, rnd.random() < 0.25
            for _ in range(rnd.randint(4, 8)):
                hrs = rnd.choice([1, 2, 3, 4])
                if trouble_today and rnd.random() < 0.4:
                    code, txt = rnd.choice(bad)
                else:
                    code, txt = rnd.choice(ok), "Drilled ahead as per program"
                    if trouble_next and rnd.random() < 0.6:
                        txt += ", " + rnd.choice(warn_words)
                md += hrs * rnd.uniform(5, 25) if code.endswith("drill") else 0
                acts.append(f"<activity><dTimStart>{t.isoformat()}</dTimStart><dTimEnd>{(t+pd.Timedelta(hours=hrs)).isoformat()}</dTimEnd>"
                            f"<md uom='m'>{md:.0f}</md><phase>drilling</phase><proprietaryCode>{code}</proprietaryCode>"
                            f"<state>{'fail' if code.startswith('interruption') else 'ok'}</state><comments>{txt}</comments></activity>")
                t += pd.Timedelta(hours=hrs)
            xml = (f"<drillReports xmlns='{NS['w']}' version='1.4.1.1'><drillReport><nameWell>{wb}</nameWell><nameWellbore>{wb}</nameWellbore>"
                   f"<wellboreInfo><dTimSpud>{spud.isoformat()}</dTimSpud></wellboreInfo>"
                   f"<statusInfo><dTim>{day.isoformat()}</dTim><md uom='m'>{md:.0f}</md><sum24Hr>Day {d+1} summary</sum24Hr></statusInfo>"
                   + "".join(acts) + "</drillReport></drillReports>")
            (folder / f"{wb.replace('/', '_').replace(' ', '_')}_{day.date()}.xml").write_text(xml)

if SYNTHETIC:
    DDR_DIR = OUT / "synthetic_ddr"
    make_synthetic_ddrs(DDR_DIR)

# %% [markdown]
# ## 1. Read the reports into an activity table
#
# The reader does not depend on one exact layout: it takes every `activity` element under the
# report and keeps all of its child fields. Look at the field counts below and check that the NPT rules
# in step 2 use the fields that are actually filled in the Volve files.

# %%
def txt(node, xp):
    r = node.xpath(xp, namespaces=NS)
    return (r[0].text or "").strip() if r else None

def parse_ddr(path):
    root = etree.parse(str(path), etree.XMLParser(resolve_entities=False, recover=True)).getroot()
    rows = []
    for rep in root.xpath("//w:drillReport", namespaces=NS):
        head = dict(file=path.name, wellbore=txt(rep, "w:nameWellbore"), report_time=txt(rep, "w:statusInfo/w:dTim"),
                    report_md=txt(rep, "w:statusInfo/w:md"), sum24=txt(rep, "w:statusInfo/w:sum24Hr"),
                    spud=txt(rep, "w:wellboreInfo/w:dTimSpud"))
        for a in rep.xpath("w:activity | w:statusInfo/w:activity", namespaces=NS):
            r = dict(head)
            for child in a:
                tag = etree.QName(child).localname
                r[f"act_{tag}"] = (child.text or "").strip()
            rows.append(r)
    return rows

rows = []
for p in sorted(DDR_DIR.glob("*.xml")):
    rows += parse_ddr(p)
acts = pd.DataFrame(rows)
for c in ("act_dTimStart", "act_dTimEnd", "report_time", "spud"):
    if c in acts:
        acts[c] = pd.to_datetime(acts[c], utc=True, errors="coerce")
acts["hours"] = (acts.act_dTimEnd - acts.act_dTimStart).dt.total_seconds() / 3600
acts["act_md"] = pd.to_numeric(acts.get("act_md"), errors="coerce")
print(acts.shape, "activities from", acts.file.nunique(), "reports and", acts.wellbore.nunique(), "wellbores")
fill = acts.notna().mean().sort_values(ascending=False).round(2)
fill.to_csv(OUT / "field_fill_rates.csv")
fill.head(25)

# %% [markdown]
# Values of the code fields. Check these on the real data before trusting the rules.

# %%
for c in ["act_proprietaryCode", "act_state", "act_stateDetailActivity", "act_typeActivityClass", "act_productive"]:
    if c in acts:
        print(f"\n{c}:\n", acts[c].value_counts().head(20).to_string())

# %% [markdown]
# ## 2. Label NPT
#
# **Rules.** An activity is NPT if any of these is true:
# the code starts with "interruption"; the state or state detail shows a failure; the activity is marked
# unplanned, downtime or not productive. The cause is taken from the code or from key words.
#
# **LLM labels (optional).** Set `ANTHROPIC_API_KEY` and `RUN_LLM=1` to label a random sample of
# activity comments with an LLM. The notebook then reports how far the LLM agrees with the rules
# (Cohen's kappa). Check a sample of disagreements by hand: that check is part of the paper's method.

# %%
CAUSES = {"repair": r"repair|fail|broke|leak|malfunction", "wait": r"wait|w\.o\.w|weather|standby",
          "stuck_pipe": r"stuck|fish|jar|pack.?off|overpull|work pipe", "losses_well_control": r"loss|kick|influx|gain|well control",
          "hole_problem": r"tight|ream|wash ?out|collapse|ledge"}

def rule_npt(r):
    code = str(r.get("act_proprietaryCode") or "").lower()
    state = (str(r.get("act_state") or "") + " " + str(r.get("act_stateDetailActivity") or "")).lower()
    cls = str(r.get("act_typeActivityClass") or "").lower()
    prod = str(r.get("act_productive") or "").lower()
    return int(code.startswith("interruption") or "fail" in state or cls in ("unplanned", "downtime") or prod == "false")

def rule_cause(r):
    text = (str(r.get("act_proprietaryCode") or "") + " " + str(r.get("act_comments") or "")).lower()
    for k, pat in CAUSES.items():
        if re.search(pat, text):
            return k
    return "other"

acts["npt_rule"] = acts.apply(rule_npt, axis=1)
acts["npt_cause"] = np.where(acts.npt_rule == 1, acts.apply(rule_cause, axis=1), "none")
print("NPT share of activities:", round(acts.npt_rule.mean(), 3))
print("NPT hours by cause:\n", acts[acts.npt_rule == 1].groupby("npt_cause").hours.sum().round(1).sort_values(ascending=False))

# %%
LLM_PROMPT = """You label activities from offshore daily drilling reports.
Activity code: {code}
Comment: {comment}
Answer with JSON only: {{"npt": true or false, "cause": one of ["repair","wait","stuck_pipe","losses_well_control","hole_problem","other","none"]}}
NPT means time lost to a problem, failure or waiting, not normal planned work."""

def llm_label(code, comment, model="claude-sonnet-4-5"):
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(model=model, max_tokens=60,
                                 messages=[{"role": "user", "content": LLM_PROMPT.format(code=code, comment=comment)}])
    out = re.search(r"\{.*\}", msg.content[0].text, re.S)
    return json.loads(out.group(0)) if out else {"npt": None, "cause": None}

if os.environ.get("RUN_LLM") == "1" and os.environ.get("ANTHROPIC_API_KEY"):
    samp = acts.sample(min(300, len(acts)), random_state=SEED).copy()
    lab = [llm_label(r.get("act_proprietaryCode"), r.get("act_comments")) for _, r in samp.iterrows()]
    samp["npt_llm"] = [int(bool(l.get("npt"))) for l in lab]
    samp["cause_llm"] = [l.get("cause") for l in lab]
    print("Agreement LLM vs rules, Cohen's kappa:", round(cohen_kappa_score(samp.npt_rule, samp.npt_llm), 3))
    samp[samp.npt_rule != samp.npt_llm].to_csv(OUT / "llm_rule_disagreements_to_check_by_hand.csv", index=False)
else:
    print("LLM labelling skipped (set RUN_LLM=1 and ANTHROPIC_API_KEY to run it).")

# %% [markdown]
# ## 3. One row per wellbore per day, target = NPT on the next day

# %%
acts["day"] = acts.act_dTimStart.dt.tz_convert(None).dt.normalize()
acts["comments"] = acts.get("act_comments", "").fillna("")
daily = acts.groupby(["wellbore", "day"]).agg(
    text=("comments", " ".join), npt_hours=("hours", lambda h: h[acts.loc[h.index, "npt_rule"] == 1].sum()),
    hours=("hours", "sum"), md_max=("act_md", "max"), n_act=("hours", "size")).reset_index().sort_values(["wellbore", "day"])
daily["md_gain"] = daily.groupby("wellbore").md_max.diff().fillna(0)
daily["day_no"] = daily.groupby("wellbore").cumcount()
daily["npt_today"] = daily.npt_hours
daily["npt_3d"] = daily.groupby("wellbore").npt_hours.transform(lambda s: s.rolling(3, min_periods=1).sum())
daily["target"] = (daily.groupby("wellbore").npt_hours.shift(-1) > 1.0).astype("float")
daily = daily[daily.target.notna()].copy()
print(daily.shape, "| share of days followed by NPT > 1 h:", round(daily.target.mean(), 3))
daily.head()

# %% [markdown]
# ## 4. Daily summaries of the real-time sensors
#
# Each real-time log is a folder of WITSML `log` XML chunks. Curves are matched by their WITSML class
# or description, because mnemonics differ between service companies (for example `PUMP` or `SPPA`
# for standpipe pressure).

# %%
CHANNELS = {"spp": r"presPump|stand ?pipe|pump pressure", "torque": r"torque", "hookload": r"hkld|hook ?load",
            "rop": r"\brop\b|rate of penetration", "flow_in": r"flowIn|flow in", "wob": r"\bwob\b|weight on bit",
            "rpm": r"\brpm\b|rotary speed|surface rpm"}

def read_log_chunk(path):
    root = etree.parse(str(path), etree.XMLParser(resolve_entities=False, recover=True)).getroot()
    log = root.xpath("//w:log", namespaces=NS)[0]
    null = txt(log, "w:nullValue") or "-999.25"
    curves = {}
    for ci in log.xpath("w:logCurveInfo", namespaces=NS):
        mn = txt(ci, "w:mnemonic")
        curves[mn] = " ".join(filter(None, [mn, txt(ci, "w:classWitsml"), txt(ci, "w:curveDescription")]))
    cols = txt(log, "w:logData/w:mnemonicList").split(",")
    data = [d.text.split(",") for d in log.xpath("w:logData/w:data", namespaces=NS)]
    df = pd.DataFrame(data, columns=cols)
    idx = txt(log, "w:indexCurve") or cols[0]
    df[idx] = pd.to_datetime(df[idx], utc=True, errors="coerce")
    df = df.set_index(idx).apply(pd.to_numeric, errors="coerce").replace(float(null), np.nan)
    ren = {}
    for mn, desc in curves.items():
        for ch, pat in CHANNELS.items():
            if mn in df.columns and ch not in ren.values() and re.search(pat, desc, re.I):
                ren[mn] = ch
                break
    return df.rename(columns=ren)[list(ren.values())], txt(log, "w:nameWellbore")

def daily_sensor_summary(rt_dir):
    parts = []
    for folder in sorted({p.parent for p in Path(rt_dir).rglob("*.xml")}):
        try:
            frames = [read_log_chunk(p) for p in sorted(folder.glob("*.xml"))]
        except Exception as e:
            print("skip", folder, e); continue
        wb = frames[0][1]
        df = pd.concat([f[0] for f in frames]).sort_index()
        if df.empty or df.index.dtype.kind != "M":
            continue
        g = df.resample("1D")
        s = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std"), g.max().add_suffix("_max")], axis=1)
        s["wellbore"] = wb
        parts.append(s.reset_index().rename(columns={s.index.name or "index": "day"}))
    if not parts:
        return pd.DataFrame(columns=["wellbore", "day"])
    out = pd.concat(parts)
    out["day"] = pd.to_datetime(out["day"]).dt.tz_localize(None).dt.normalize()
    return out.groupby(["wellbore", "day"]).mean(numeric_only=True).reset_index()

if RT_DIR.exists() and any(RT_DIR.rglob("*.xml")):
    sensors = daily_sensor_summary(RT_DIR)
    daily = daily.merge(sensors, on=["wellbore", "day"], how="left")
    print("Days with sensor data:", round(daily.filter(like="_mean").notna().any(axis=1).mean(), 3))
else:
    print("No real-time folder found: models use report numbers only for the 'sensors and numbers' set.")

# %% [markdown]
# ## 5. Models with wellbores held out
#
# - **Text only**: TF-IDF of the day's comments, logistic regression.
# - **Numbers and sensors only**: depth gain, NPT so far, day number, sensor summaries, gradient boosting.
# - **Both**: text and numbers together.

# %%
NUM = [c for c in daily.columns if c in ("md_gain", "day_no", "npt_today", "npt_3d", "hours", "n_act")
       or c.endswith(("_mean", "_std", "_max"))]
groups = daily.wellbore.values
n_splits = min(5, daily.wellbore.nunique())
rows, preds = [], []
for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(daily, groups=groups)):
    a, b = daily.iloc[tr], daily.iloc[te]
    if a.target.nunique() < 2 or b.target.nunique() < 2:
        continue
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    Xa_t, Xb_t = vec.fit_transform(a.text), vec.transform(b.text)
    m_text = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xa_t, a.target)
    p_text = m_text.predict_proba(Xb_t)[:, 1]
    m_num = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=SEED).fit(a[NUM], a.target)
    p_num = m_num.predict_proba(b[NUM])[:, 1]
    mu, sd = a[NUM].mean(), a[NUM].std().replace(0, 1)
    Xa_b = hstack([Xa_t, csr_matrix(((a[NUM] - mu) / sd).fillna(0).values)])
    Xb_b = hstack([Xb_t, csr_matrix(((b[NUM] - mu) / sd).fillna(0).values)])
    m_both = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xa_b, a.target)
    p_both = m_both.predict_proba(Xb_b)[:, 1]
    for name, p in (("text only", p_text), ("numbers and sensors", p_num), ("both", p_both)):
        rows.append(dict(fold=k, model=name, f1=f1_score(b.target, p >= 0.5), pr_auc=average_precision_score(b.target, p),
                         base_rate=b.target.mean()))
res = pd.DataFrame(rows)
summary = res.groupby("model")[["f1", "pr_auc", "base_rate"]].agg(["mean", "std"]).round(3)
summary.to_csv(OUT / "model_comparison.csv")
if SYNTHETIC:
    print("SYNTHETIC DATA: these numbers only show the code runs. Do not report them.")
summary

# %%
ax = res.groupby("model")[["f1", "pr_auc"]].mean().plot.bar(rot=0, figsize=(6, 4))
ax.set_ylim(0, 1); ax.set_title("Next-day NPT warning, wellbores held out" + (" (SYNTHETIC)" if SYNTHETIC else ""))
plt.tight_layout(); plt.savefig(OUT / "fig_models.png", dpi=150); plt.show()

# %% [markdown]
# ## 6. What drives the warning
#
# Words with the largest weights in the text model (last fold), and the most useful numeric features.

# %%
terms = pd.Series(m_text.coef_[0], index=vec.get_feature_names_out()).sort_values()
print("Words that point to NPT tomorrow:\n", terms.tail(15)[::-1].round(2).to_string())
pi = permutation_importance(m_num, b[NUM], b.target, scoring="average_precision", n_repeats=5, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=NUM).sort_values(ascending=False).head(10).round(4)
imp.to_csv(OUT / "numeric_importance.csv")
imp

# %% [markdown]
# ## 7. Check on REAL Volve data: well NO 15/9-F-1 C
#
# This part uses real Volve real-time sensor data (about 3-second steps, 22 to 28 August 2013) and the
# 255 rig-floor remarks for the same well and time, taken from the public repository
# `YamengGu/volve-drilling-anomaly` (MIT licence; Volve data under the Equinor Open Data Licence).
# Get it with:
#
# ```
# git clone --depth 1 https://github.com/YamengGu/volve-drilling-anomaly.git data/volve_demo_repo
# ```
#
# and set `VOLVE_DEMO_DIR=data/volve_demo_repo/data/raw`. It shows that text and sensor data can be lined
# up in time, which step 4 relies on. These remarks contain no real NPT events, so no model is trained here.

# %%
demo_ok = (DEMO_DIR / "F-1C_drilling.parquet").exists()
if demo_ok:
    rt = pd.read_parquet(DEMO_DIR / "F-1C_drilling.parquet")
    rt["time"] = pd.to_datetime(rt["t"], unit="ms", utc=True)
    msgs = pd.DataFrame(json.load(open(DEMO_DIR / "F-1C_messages.json")))
    msgs["time"] = pd.to_datetime(msgs["t"], unit="ms", utc=True)
    rt = rt.set_index("time")
    hourly = rt[["spp", "torque", "hookload", "rop", "flow_in", "hole_depth"]].resample("1h").agg(["mean", "std"])
    hourly.columns = [f"{a}_{b}" for a, b in hourly.columns]
    msgs["hour"] = msgs.time.dt.floor("1h")
    text_h = msgs.groupby("hour").text.apply(" | ".join)
    joined = hourly.join(text_h.rename("remarks"), how="left")
    joined["remarks"] = joined.remarks.fillna("")
    print("Hours of sensor data:", len(hourly), "| hours with at least one remark:", (joined.remarks != "").sum())
    msgs["flag"] = msgs.text.str.contains("|".join(CAUSES.values()), case=False, regex=True)
    print("Remarks matching trouble key words:", int(msgs.flag.sum()), "of", len(msgs))
    joined.to_csv(OUT / "real_F1C_hourly_sensors_and_remarks.csv")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    (rt.spp / 1e5).resample("5min").mean().plot(ax=ax[0]); ax[0].set_ylabel("SPP (bar)")
    (rt.hole_depth).resample("5min").max().plot(ax=ax[1]); ax[1].set_ylabel("hole depth (m)")
    for t in msgs.time:
        ax[0].axvline(t, color="gray", alpha=0.15, lw=0.6)
    ax[0].set_title("Real Volve F-1 C: standpipe pressure with rig-floor remarks (grey lines)")
    plt.tight_layout(); plt.savefig(OUT / "fig_real_F1C.png", dpi=150); plt.show()
else:
    print("Real F-1 C sample not found. See the instructions above.")
