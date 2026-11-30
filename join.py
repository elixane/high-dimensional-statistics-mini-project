import sys
from pathlib import Path

import numpy as np
import pandas as pd

turbines = ["T01", "T02", "T04", "T05", "T06", "T07", "T08", "T09"]
target = "T01"
rated_kw = 2050
signals = ["wind_speed", "wind_speed_sd", "wind_dir_sin", "wind_dir_cos",
           "power_kw", "ambient_temp", "pitch"]
lags = [0, 1, 2, 3, 4, 5]    # lag k = value in hour t-k, where t is the forecast origin
expected_hours = 744    # March: 31 days x 24 hours


def load_turbine(folder, tid):
    path = Path(folder) / f"hourly_{tid}.csv"
    if not path.exists():
        sys.exit(f"Missing file: {path}")
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    if df.index.duplicated().any():
        sys.exit(f"Duplicated hours in {path}")
    missing = [f"{tid}_{s}" for s in signals if f"{tid}_{s}" not in df.columns]
    if missing:
        sys.exit(f"Columns missing in {path}: {missing}")
    print(f"  {tid}: {len(df)} hours, {int(df[f'{tid}_power_kw'].isna().sum())} with missing power")
    return df


def join_turbines(frames):
    """Join on time and make sure the result is a complete, ordered hourly grid."""
    joined = pd.concat(frames, axis=1, join="outer").sort_index()
    full = pd.date_range(joined.index.min(), joined.index.max(), freq="1h")
    if not joined.index.equals(full):
        print(f"  Warning: time grid incomplete ({len(joined)} of {len(full)} hours), reindexing")
        joined = joined.reindex(full)
    if len(joined) != expected_hours:
        print(f"  Warning: {len(joined)} hours, expected {expected_hours}")
    joined.index.name = "time"
    return joined


def build_design(joined):
    """Create lagged predictors, calendar terms and the response."""
    lagged = {}
    for tid in turbines:
        for s in signals:
            x = joined[f"{tid}_{s}"]
            for k in lags:
                lagged[f"{tid}_{s}_lag{k}"] = x.shift(k)
    X = pd.DataFrame(lagged, index=joined.index)

    # Hour of day of the target hour (known in advance, so not leakage)
    target_time = joined.index + pd.Timedelta(hours=1)
    X["hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)

    # Response: target turbine's power in the next hour, as a fraction of rated power
    y = (joined[f"{target}_power_kw"].shift(-1) / rated_kw).clip(0, 1).rename("y")

    # Downtime of the target in the next hour, used only for filtering
    target_down_next = joined[f"{target}_downtime_intervals"].shift(-1)

    out = pd.concat(
        [pd.Series(target_time, index=joined.index, name="target_time"), y, X], axis=1
    )
    return out, X.columns.tolist(), target_down_next


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else folder / "design_matrix.csv"

    print("Loading hourly files:")
    joined = join_turbines([load_turbine(folder, tid) for tid in turbines])

    out, predictors, down_next = build_design(joined)
    n_start = len(out)

    # Drop rows step by step, reporting how many each rule removes
    keep = out["y"].notna()
    print(f"\nRows: {n_start}")
    print(f"  dropped, response missing: {int((~keep).sum())}")
    rule = keep & (down_next == 0)
    print(f"  dropped, target downtime in hour t+1: {int((keep & ~rule).sum())}")
    keep = rule
    rule = keep & out[predictors].notna().all(axis=1)
    print(f"  dropped, any predictor missing:  {int((keep & ~rule).sum())}")
    keep = rule

    final = out[keep]
    final.to_csv(out_path, float_format="%.6f")

    print(f"\nFinal design matrix: n = {len(final)} rows, p = {len(predictors)} predictors")
    print(f"Written to: {out_path}")


if __name__ == "__main__":
    main()