# %% [markdown]
# # Proposal C: Satellite and AI check of gas flaring in Nigeria
#
# **Journal paper 2 notebook.** Data: VIIRS Nightfire (Earth Observation Group, Payne Institute,
# Colorado School of Mines), yearly flare volumes from the same group, reported figures (NOSDRA Gas Flare
# Tracker or company reports) and UNEP IMEO methane plume data.
#
# Pipeline:
#
# 1. Load nightly VIIRS Nightfire detections and keep gas flares in the Niger Delta.
# 2. Group detections into flare sites (DBSCAN on distance).
# 3. Build monthly features per site.
# 4. Learn flared volume from the satellite signal, tested with sites held out, and compare with a
#    simple straight-line calibration.
# 5. Estimate monthly volume per site and flag new flares and sudden rises.
# 6. Compare with reported figures and list the largest gaps.
# 7. Check whether large flare sites also have methane plumes.
#
# **Get the data** (free, an EOG account is needed for the nightly files):
#
# ```
# data/viirs/vnf_daily/      <- VIIRS Nightfire nightly CSV files (ezCSV is enough), .csv or .csv.gz
# data/viirs/annual/         <- yearly flare volume Excel files (one per year)
# data/reported/flares.csv   <- reported figures (columns: site, operator, lat, lon, year, volume_mmscf)
# data/methane/plumes.csv    <- methane plume list from UNEP IMEO Eye on Methane (columns: lat, lon, date)
# ```
#
# **Important limit.** There is no public meter data for Nigerian flares. The yearly volumes used as the
# target are themselves satellite estimates, so this notebook does not claim to be more accurate than them.
# Its value is monthly site-level figures, change detection and the comparison with reported figures.
# If metered or reported volumes from another region are added as `TARGET_TABLE`, the model can be trained
# on those instead.
#
# If the data folders are missing, the notebook makes a **synthetic** test set so the code can be checked.
# Synthetic results mean nothing and must not be reported.

# %%
import os, re, glob, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
VNF_DIR = Path(os.environ.get("VNF_DIR", "../data/viirs/vnf_daily"))
ANNUAL_DIR = Path(os.environ.get("ANNUAL_DIR", "../data/viirs/annual"))
REPORTED_CSV = Path(os.environ.get("REPORTED_CSV", "../data/reported/flares.csv"))
PLUMES_CSV = Path(os.environ.get("PLUMES_CSV", "../data/methane/plumes.csv"))
TARGET_TABLE = os.environ.get("TARGET_TABLE")  # optional metered volumes from another region
OUT = Path(os.environ.get("OUT_DIR", "../results/C")); OUT.mkdir(parents=True, exist_ok=True)
BBOX = dict(lat_min=3.5, lat_max=7.0, lon_min=4.0, lon_max=9.5)   # Niger Delta, onshore and offshore
TEMP_MIN, TEMP_MAX = 1400, 2500   # gas flares burn at about 1,500 to 2,000 K; lower values are mostly fires
SITE_EPS_KM, SITE_MIN_NIGHTS = 1.0, 10
SEED = 0
rng = np.random.default_rng(SEED)
SYNTHETIC = not (VNF_DIR.exists() and any(VNF_DIR.glob("*.csv*")))
print("Real VIIRS files found" if not SYNTHETIC else "No VIIRS files found: using SYNTHETIC test data")

# %% [markdown]
# ## 0. Synthetic test data (only used when the real files are missing)

# %%
def make_synthetic():
    n_sites, nights = 60, pd.date_range("2019-01-01", "2024-12-31", freq="D")
    sites = pd.DataFrame(dict(site_true=range(n_sites), lat=rng.uniform(4.3, 6.2, n_sites), lon=rng.uniform(5.2, 8.2, n_sites),
                              base_rh=rng.lognormal(1.0, 0.8, n_sites), start=rng.choice(nights[:1500], n_sites),
                              trend=rng.normal(0, 0.15, n_sites)))
    sites.loc[rng.choice(n_sites, 8, replace=False), "start"] = rng.choice(nights[1500:], 8)   # new flares
    rows = []
    for s in sites.itertuples():
        on = nights[nights >= s.start]
        clear = rng.random(len(on)) < 0.45                                 # cloud cover removes many nights
        yrs = (on.year - 2019).values
        rh = s.base_rh * (1 + s.trend) ** yrs * rng.lognormal(0, 0.35, len(on))
        if s.site_true % 11 == 0:                                         # sudden rise at some sites
            rh = np.where(on >= pd.Timestamp("2023-06-01"), rh * 3, rh)
        d = pd.DataFrame(dict(Date_Mscan=on[clear], Lat_GMTCO=s.lat + rng.normal(0, 0.003, clear.sum()),
                              Lon_GMTCO=s.lon + rng.normal(0, 0.003, clear.sum()), Temp_BB=rng.normal(1800, 120, clear.sum()),
                              RH=rh[clear]))
        rows.append(d)
    fires = pd.DataFrame(dict(Date_Mscan=rng.choice(nights, 3000), Lat_GMTCO=rng.uniform(4, 7, 3000), Lon_GMTCO=rng.uniform(4.5, 9, 3000),
                              Temp_BB=rng.normal(1000, 150, 3000), RH=rng.lognormal(0, 1, 3000)))
    vnf = pd.concat(rows + [fires], ignore_index=True)
    annual = []
    for s in sites.itertuples():
        g = vnf[(abs(vnf.Lat_GMTCO - s.lat) < 0.01) & (abs(vnf.Lon_GMTCO - s.lon) < 0.01)]
        for y, gy in g.groupby(pd.to_datetime(g.Date_Mscan).dt.year):
            annual.append(dict(Latitude=s.lat, Longitude=s.lon, Year=y, BCM=0.00005 * gy.RH.sum() * rng.lognormal(0, 0.1)))
    reported = pd.DataFrame(annual).rename(columns={"Latitude": "lat", "Longitude": "lon", "Year": "year"})
    reported["volume_mmscf"] = reported.BCM * 35314.7 * rng.uniform(0.5, 1.1, len(reported))
    reported["site"] = [f"FS-{i}" for i in range(len(reported))]
    reported["operator"] = rng.choice(["Operator A", "Operator B", "Operator C"], len(reported))
    big = sites.sort_values("base_rh").tail(12)
    plumes = pd.DataFrame(dict(lat=big.lat + 0.004, lon=big.lon + 0.004, date="2023-05-01"))
    return vnf, pd.DataFrame(annual), reported.drop(columns="BCM"), plumes

if SYNTHETIC:
    vnf_raw, annual_raw, reported, plumes = make_synthetic()
else:
    vnf_raw = pd.concat([pd.read_csv(p, low_memory=False) for p in sorted(VNF_DIR.glob("*.csv*"))], ignore_index=True)
    annual_raw = pd.concat([pd.read_excel(p).assign(_file=p.name) for p in sorted(ANNUAL_DIR.glob("*.xls*"))], ignore_index=True) \
        if ANNUAL_DIR.exists() else pd.DataFrame()
    reported = pd.read_csv(REPORTED_CSV) if REPORTED_CSV.exists() else pd.DataFrame()
    plumes = pd.read_csv(PLUMES_CSV) if PLUMES_CSV.exists() else pd.DataFrame()
print("nightly rows:", len(vnf_raw), "| yearly rows:", len(annual_raw), "| reported rows:", len(reported), "| plumes:", len(plumes))

# %% [markdown]
# ## 1. Find the columns and keep gas flares in the Niger Delta
#
# Column names differ a little between VIIRS Nightfire versions, so they are found by pattern.
# Check the printed mapping. If a column is wrong, set it by hand in `COLS`.

# %%
def find_col(df, patterns):
    for pat in patterns:
        for c in df.columns:
            if re.fullmatch(pat, str(c), re.I):
                return c
    return None

COLS = dict(date=find_col(vnf_raw, [r"date_mscan", r"date.*", r"time.*"]),
            lat=find_col(vnf_raw, [r"lat_gmtco", r"lat.*"]), lon=find_col(vnf_raw, [r"lon_gmtco", r"lon.*"]),
            temp=find_col(vnf_raw, [r"temp_bb", r"temp.*"]), rh=find_col(vnf_raw, [r"rh", r"rhi", r"rh_.*", r"radiant.*"]))
print("Column mapping:", COLS)

vnf = pd.DataFrame({k: vnf_raw[v] for k, v in COLS.items()})
vnf["date"] = pd.to_datetime(vnf["date"], errors="coerce")
for c in ("lat", "lon", "temp", "rh"):
    vnf[c] = pd.to_numeric(vnf[c], errors="coerce")
n0 = len(vnf)
vnf = vnf[vnf.lat.between(BBOX["lat_min"], BBOX["lat_max"]) & vnf.lon.between(BBOX["lon_min"], BBOX["lon_max"])]
n1 = len(vnf)
vnf = vnf[vnf.temp.between(TEMP_MIN, TEMP_MAX) & (vnf.rh > 0) & vnf.date.notna()].copy()
print(f"{n0} rows -> {n1} in the Niger Delta box -> {len(vnf)} flare-like detections")

# %% [markdown]
# ## 2. Group detections into flare sites
#
# DBSCAN with the haversine distance: detections within 1 km of each other belong to the same site.
# A site must be seen on at least 10 nights. Export the sites and check a sample by eye on free
# Sentinel-2 images (for example in QGIS or the Copernicus Browser).

# %%
coords = np.radians(vnf[["lat", "lon"]].values)
db = DBSCAN(eps=SITE_EPS_KM / 6371.0, min_samples=SITE_MIN_NIGHTS, metric="haversine", algorithm="ball_tree").fit(coords)
vnf["site"] = db.labels_
vnf = vnf[vnf.site >= 0].copy()
sites = vnf.groupby("site").agg(lat=("lat", "median"), lon=("lon", "median"), nights=("date", "nunique"),
                                first_seen=("date", "min"), last_seen=("date", "max"), mean_temp=("temp", "mean"),
                                mean_rh=("rh", "mean")).reset_index()
sites.to_csv(OUT / "flare_sites.csv", index=False)
print(len(sites), "flare sites found")
sites.sort_values("mean_rh", ascending=False).head(10)

# %% [markdown]
# ## 3. Monthly features per site

# %%
vnf["month"] = vnf.date.dt.to_period("M").dt.to_timestamp()
monthly = vnf.groupby(["site", "month"]).agg(nights=("date", "nunique"), rh_sum=("rh", "sum"), rh_mean=("rh", "mean"),
                                             rh_max=("rh", "max"), temp_mean=("temp", "mean")).reset_index()
days_in_month = monthly.month.dt.days_in_month
monthly["detect_rate"] = monthly.nights / days_in_month
monthly["rh_rate"] = monthly.rh_mean * monthly.detect_rate    # average heat per night, counting nights not seen as 0
monthly["year"] = monthly.month.dt.year
print(monthly.shape)

# %% [markdown]
# ## 4. Learn flared volume from the satellite signal
#
# Target: yearly volume per site (BCM) from the yearly files, matched to our sites by distance (within 2 km).
# Features: the same signal summed over the year. Two models are compared with sites held out:
# a straight line through the origin on the yearly heat sum (the standard approach) and gradient boosting
# on all features.

# %%
def nearest_site(lat, lon, max_km=2.0):
    d = np.sqrt(((sites.lat.values - lat) * 111) ** 2 + ((sites.lon.values - lon) * 111 * np.cos(np.radians(lat))) ** 2)
    i = int(np.argmin(d))
    return int(sites.site.values[i]) if d[i] <= max_km else -1

if TARGET_TABLE:
    target = pd.read_csv(TARGET_TABLE)   # needs lat, lon, year, BCM
else:
    a = annual_raw.copy()
    lat_c, lon_c = find_col(a, [r"lat.*"]), find_col(a, [r"lon.*"])
    bcm_c = find_col(a, [r"bcm", r"bcm.*", r".*bcm.*"])
    year_c = find_col(a, [r"year"])
    if year_c is None:   # EOG yearly files carry the year in the file name or column name
        a["year"] = a["_file"].str.extract(r"(20\d\d)").astype(float) if "_file" in a else np.nan
        year_c = "year"
    target = pd.DataFrame(dict(lat=a[lat_c], lon=a[lon_c], year=a[year_c], BCM=pd.to_numeric(a[bcm_c], errors="coerce")))
target["site"] = [nearest_site(la, lo) for la, lo in zip(target.lat, target.lon)]
target = target[(target.site >= 0) & (target.BCM > 0)]

yearly = monthly.groupby(["site", "year"]).agg(rh_sum=("rh_sum", "sum"), rh_rate=("rh_rate", "mean"), rh_max=("rh_max", "max"),
                                               nights=("nights", "sum"), temp_mean=("temp_mean", "mean"),
                                               months_seen=("month", "nunique")).reset_index()
train = yearly.merge(target.groupby(["site", "year"]).BCM.sum().reset_index(), on=["site", "year"])
FEATS = ["rh_sum", "rh_rate", "rh_max", "nights", "temp_mean", "months_seen"]
print(len(train), "site-years with a target")

rows, oof = [], np.zeros(len(train))
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(train, groups=train.site)):
    a, b = train.iloc[tr], train.iloc[te]
    lin = LinearRegression(fit_intercept=False).fit(a[["rh_sum"]], a.BCM)
    gb = HistGradientBoostingRegressor(max_iter=300, random_state=SEED).fit(a[FEATS], np.log1p(a.BCM * 1000))
    p_lin, p_gb = lin.predict(b[["rh_sum"]]), np.expm1(gb.predict(b[FEATS])) / 1000
    oof[te] = p_gb
    for name, p in (("straight line on heat sum", p_lin), ("gradient boosting", p_gb)):
        rows.append(dict(fold=k, model=name, r2=r2_score(b.BCM, p), mae_bcm=mean_absolute_error(b.BCM, p)))
cv = pd.DataFrame(rows).groupby("model")[["r2", "mae_bcm"]].agg(["mean", "std"]).round(4)
cv.to_csv(OUT / "volume_model_cv.csv")
if SYNTHETIC:
    print("SYNTHETIC DATA: these numbers only show the code runs. Do not report them.")
cv

# %% [markdown]
# ## 5. Monthly volume per site and change alerts
#
# The model is trained on all site-years, then applied to each month (monthly signal scaled to a year,
# then divided by 12). Alerts:
#
# - **new flare**: first seen after the first 12 months of the record,
# - **sudden rise**: a month more than 3 times the site's own median of the previous 12 months.

# %%
gb_all = HistGradientBoostingRegressor(max_iter=300, random_state=SEED).fit(train[FEATS], np.log1p(train.BCM * 1000))
m = monthly.copy()
m["rh_sum"] = m.rh_sum * 12; m["nights"] = m.nights * 12; m["months_seen"] = 12
m["bcm_month"] = np.expm1(gb_all.predict(m[FEATS])) / 1000 / 12
m = m.sort_values(["site", "month"])
m["median_prev12"] = m.groupby("site").bcm_month.transform(lambda s: s.shift(1).rolling(12, min_periods=6).median())
m["sudden_rise"] = m.bcm_month > 3 * m.median_prev12
record_start = m.month.min()
new_sites = sites[sites.first_seen > record_start + pd.DateOffset(months=12)]
m[["site", "month", "nights", "bcm_month", "sudden_rise"]].to_csv(OUT / "monthly_site_volumes.csv", index=False)
alerts = m[m.sudden_rise][["site", "month", "bcm_month", "median_prev12"]]
alerts.to_csv(OUT / "alerts_sudden_rise.csv", index=False)
print(len(new_sites), "new flare sites |", alerts.site.nunique(), "sites with a sudden rise")

fig, ax = plt.subplots(figsize=(9, 4))
(m.groupby("month").bcm_month.sum()).plot(ax=ax)
ax.set_ylabel("estimated BCM per month"); ax.set_title("Estimated monthly flared gas, Niger Delta" + (" (SYNTHETIC)" if SYNTHETIC else ""))
plt.tight_layout(); plt.savefig(OUT / "fig_monthly_total.png", dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(6, 6))
tot = m.groupby("site").bcm_month.sum().rename("bcm").reset_index().merge(sites, on="site")
ax.scatter(tot.lon, tot.lat, s=10 + 400 * tot.bcm / tot.bcm.max(), alpha=0.5)
ax.scatter(new_sites.lon, new_sites.lat, marker="x", color="k", label="new flare")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.legend(); ax.set_title("Flare sites, size = total volume")
plt.tight_layout(); plt.savefig(OUT / "fig_site_map.png", dpi=150); plt.show()

# %% [markdown]
# ## 6. Compare with reported figures
#
# Reported volumes are converted from MMSCF to BCM (1 BCM = 35,314.7 MMSCF) and matched to satellite
# sites within 2 km. A ratio below 1 means less was reported than the satellite estimate.

# %%
if len(reported):
    rep = reported.copy()
    rep["site"] = [nearest_site(la, lo) for la, lo in zip(rep.lat, rep.lon)]
    rep["bcm_reported"] = rep.volume_mmscf / 35314.7
    sat_year = m.groupby(["site", "year"]).bcm_month.sum().rename("bcm_satellite").reset_index()
    comp = rep[rep.site >= 0].groupby(["site", "year", "operator"]).bcm_reported.sum().reset_index().merge(sat_year, on=["site", "year"])
    comp["ratio_reported_to_satellite"] = comp.bcm_reported / comp.bcm_satellite
    by_op = comp.groupby(["operator", "year"])[["bcm_reported", "bcm_satellite"]].sum()
    by_op["ratio"] = by_op.bcm_reported / by_op.bcm_satellite
    by_op.round(4).to_csv(OUT / "reported_vs_satellite_by_operator.csv")
    comp.sort_values("ratio_reported_to_satellite").head(20).to_csv(OUT / "largest_gaps.csv", index=False)
    print("Unmatched reported rows:", int((rep.site < 0).sum()), "of", len(rep))
    display_table = by_op.round(4)
else:
    display_table = "No reported figures found. Add data/reported/flares.csv."
display_table

# %% [markdown]
# ## 7. Do the large flare sites also have methane plumes?

# %%
if len(plumes):
    plumes["site"] = [nearest_site(la, lo, max_km=2.0) for la, lo in zip(plumes.lat, plumes.lon)]
    tot["has_plume"] = tot.site.isin(plumes.site[plumes.site >= 0])
    a, b = tot[tot.has_plume].bcm, tot[~tot.has_plume].bcm
    if len(a) and len(b):
        stat = mannwhitneyu(a, b, alternative="greater")
        print(f"Sites with plumes: {len(a)}, median {a.median():.4f} BCM | without: {len(b)}, median {b.median():.4f} BCM "
              f"| Mann-Whitney p = {stat.pvalue:.4g}")
else:
    print("No plume file found. Add data/methane/plumes.csv.")
