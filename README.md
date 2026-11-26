# AI for Petroleum Engineering: Thesis and Paper Notebooks

Code for three studies aligned with the PTDF 2026 Annual Oil and Gas Research Grant.

| Notebook | Study | Role | PTDF theme | Data | Status |
| --- | --- | --- | --- | --- | --- |
| `notebooks/B_3w_well_early_warning.ipynb` | Early warning of failures in offshore oil wells | Thesis and grant application | 2 (also 6) | Petrobras 3W 2.0, CC BY 4.0 | Run on the full real dataset |
| `notebooks/A_volve_ddr_npt_prediction.ipynb` | Predicting drilling trouble (NPT) from daily drilling reports and real-time data | Journal paper 1 | 6 | Equinor Volve, Equinor Open Data Licence | Code tested; runs on synthetic reports until the real reports are downloaded. Real-time reader tested on real Volve data |
| `notebooks/C_nigeria_flaring_viirs.ipynb` | Satellite and AI check of gas flaring in Nigeria | Journal paper 2 | 3 and 5 | VIIRS Nightfire (EOG), reported figures, UNEP IMEO | Code tested; runs on synthetic data until the real files are downloaded |

Results from synthetic data only show that the code runs. Never report them.

## Setup

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the data

Data is not stored in this repository. Put it under `data/` (ignored by git).

**Notebook B (3W), about 2 GB:**

```
git clone https://github.com/petrobras/3W.git data/3W
```

**Notebook A (Volve):**

1. Daily drilling reports (1,759 XML files, about 21 MB): Equinor Volve listing on the Databricks Marketplace
   (provider `equinorasa`, share `equinoropendata_volve`), folder
   `Well_technical_data/Daily Drilling Report - XML Version`. Save to `data/volve/ddr_xml/`.
2. Real-time drilling logs (optional): folder `WITSML Realtime drilling data` from the same listing or the
   Equinor Volve data village. Save to `data/volve/realtime/`.
3. Real sample used in section 7 of the notebook:

```
git clone --depth 1 https://github.com/YamengGu/volve-drilling-anomaly.git data/volve_demo_repo
export VOLVE_DEMO_DIR=data/volve_demo_repo/data/raw
```

**Notebook C (flaring):**

1. Register a free account with the Earth Observation Group (eogdata.mines.edu) and download VIIRS Nightfire
   nightly CSV files covering Nigeria to `data/viirs/vnf_daily/`.
2. Download the yearly flare volume Excel files to `data/viirs/annual/`.
3. Reported figures (NOSDRA Gas Flare Tracker or company reports) to `data/reported/flares.csv` with columns
   `site, operator, lat, lon, year, volume_mmscf`.
4. Methane plume list from the UNEP IMEO Eye on Methane platform to `data/methane/plumes.csv` with columns
   `lat, lon, date`.

## Running

Open the notebooks in Jupyter from the `notebooks/` folder, or run them headless:

```
cd notebooks
THREEW_DIR=../data/3W/dataset jupyter nbconvert --to notebook --execute --inplace B_3w_well_early_warning.ipynb
```

Useful settings (environment variables):

- `QUICK=1` (Notebook B): small sample for a fast test run.
- `RUN_PRETRAINED=1` (Notebook B): pretrained Chronos time series model. Needs a GPU, for example Google Colab,
  and `pip install chronos-forecasting torch`.
- `RUN_LLM=1` and `ANTHROPIC_API_KEY` (Notebook A): label activities with an LLM and measure agreement with the rules.

Each `.ipynb` has a matching `.py` file in the same folder (jupytext percent format), which is easier to read in diffs.

## Hardware used for the saved results

Notebook B was run on 2 CPU cores and 7 GB RAM with no GPU. Building the features from all 2,228 files and
running the three experiments takes roughly 1 to 2 hours on that machine.

## Saved results (Notebook B, full real dataset)

All scores are on real wells the model never saw (5 folds, whole wells held out). Files are in `results/B/`.

| Measure | Real data only | Real + simulated + drawn |
| --- | --- | --- |
| Detection F1 (normal vs event) | 0.651 | 0.656 |
| Recall in the early (transient) phase | 0.603 | 0.637 |
| Diagnosis macro F1 (which event) | 0.272 | 0.207 |

Simulated data has mixed effects by event type. Early-phase recall for abrupt increase of BSW rises from 0.12 to 0.52,
but for quick restriction in PCK it falls from 0.54 to 0.13 (`results/B/exp1_recall_by_event.csv`).

Early warning (482 real event recordings, real-data model, alarm after 3 minutes above the threshold):

| Threshold | Detected | Caught in early phase (where one exists) | Median delay (min) | False alarms per day |
| --- | --- | --- | --- | --- |
| 0.5 | 0.70 | 0.85 | 2.0 | 14.2 |
| 0.7 | 0.63 | 0.78 | 2.0 | 8.4 |
| 0.9 | 0.55 | 0.70 | 4.5 | 6.2 |

The false alarm rate is the main weakness to fix in the thesis.
