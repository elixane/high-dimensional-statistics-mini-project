# One-hour-ahead wind turbine power forecasting with ridge, lasso and elastic net

Code for a mini project for MATH4287 High Dimensional Statistics (Durham).
It forecasts the power of turbine T01 at Penmanshiel wind farm (UK, March 2023) one hour ahead, using eight turbines' lagged SCADA measurements. Ridge, lasso and elastic net are compared with a persistence benchmark.

## Files

| File | Purpose |
|---|---|
| `preprocess_turbine.py` | Cleans one turbine's raw 10-minute file: keeps the relevant signals, removes duplicate rows, masks downtime, averages to hourly values, and writes `hourly_T<id>.csv`. |
| `build_design_matrix.py` | Joins the hourly files of the eight turbines, adds lagged predictors (lags 0–5) and hour-of-day terms, builds the response (T01 power in the next hour as a fraction of rated power), and writes `design_matrix.csv`. |
| `<analysis_file>.R` | Rolling-window fitting, forecasting and evaluation, plus the tables and figures used in the report. |

## Data

The raw data are not included. They are the Penmanshiel SCADA data released by Cubico Sustainable Investments under CC-BY-4.0 and available on Zenodo. 

## How to run

1. Run `preprocess_turbine.py` once for each turbine file (T01, T02, T04, T05, T06, T07, T08, T09). T10 is excluded because about 25% of its hours are missing.
2. Run `build_design_matrix.py` to join the hourly files and create `design_matrix.csv`.
3. Set the path to `design_matrix.csv` at the top of the R script and run it.

## Requirements

- Python 3 with `pandas` and `numpy`
- R with the packages `glmnet`, `pheatmap`, `readr`
The R script uses `set.seed(1)`, so the random folds in the blocked-versus-random comparison are reproducible.
