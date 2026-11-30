import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Raw column name -> short name used in the output
columns = {
    "Wind speed (m/s)": "wind_speed",
    "Wind speed, Standard deviation (m/s)": "wind_speed_sd",
    "Wind direction (°)": "wind_dir",
    "Power (kW)": "power_kw",
    "Nacelle ambient temperature (°C)": "ambient_temp",
    # The combined pitch column is empty in these files, so average blades A, B, C
    "Blade angle (pitch position) A (°)": "pitch_a",
    "Blade angle (pitch position) B (°)": "pitch_b",
    "Blade angle (pitch position) C (°)": "pitch_c",
    # Used only for filtering, not as predictors
    "Lost Production to Downtime (kWh)": "lost_downtime",
    "Time-based System Avail.": "availability",
}
time_col = "Date and time"


def read_greenbyte(path):
    """Read a Greenbyte export: comment lines, then a header line starting with '# '."""
    turbine_id = None
    header_line_no = None
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            m = re.match(r"#\s*Turbine:\s*(.+)", line)
            if m:
                num = re.search(r"(\d+)\s*$", m.group(1).strip())
                turbine_id = f"T{int(num.group(1)):02d}" if num else m.group(1).strip()
            if line.lstrip("# ").startswith(time_col):
                header = next(csv.reader([line.lstrip("# ").rstrip("\n")]))
                header_line_no = i
                break
    if header_line_no is None:
        sys.exit(f"Could not find the header line starting with '{time_col}' in {path}")

    missing = [c for c in columns if c not in header]
    if missing:
        sys.exit(f"columns not found in {path}: {missing}")

    df = pd.read_csv(
        path,
        skiprows=header_line_no + 1,
        header=None,
        names=header,
        usecols=[time_col] + list(columns),
        na_values=["NaN"],
    )
    df = df.rename(columns=columns)
    df[time_col] = pd.to_datetime(df[time_col])
    return df, turbine_id


def remove_duplicate_rows(df):
    """For each timestamp keep the row with the most non-missing values."""
    value_cols = [c for c in df.columns if c != time_col]
    df = df.assign(_n_valid=df[value_cols].notna().sum(axis=1))
    df = df.sort_values([time_col, "_n_valid"], ascending=[True, False])
    df = df.drop_duplicates(subset=time_col, keep="first")
    return df.drop(columns="_n_valid").set_index(time_col)


def mask_downtime(df):
    """Set signals to NaN in intervals where the turbine was (partly) down."""
    down = (df["lost_downtime"] > 0) | (df["availability"] < 1)
    signal_cols = ["wind_speed", "wind_speed_sd", "wind_dir", "power_kw",
                   "ambient_temp", "pitch_a", "pitch_b", "pitch_c"]
    df.loc[down, signal_cols] = np.nan
    df["downtime_flag"] = down.astype(int)
    return df


def to_hourly(df):
    """Average 10-minute data to hourly. Hours are labelled by their start time."""
    df = df.copy()
    df["pitch"] = df[["pitch_a", "pitch_b", "pitch_c"]].mean(axis=1)
    rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    feats = ["wind_speed", "wind_speed_sd", "wind_dir_sin", "wind_dir_cos",
             "power_kw", "ambient_temp", "pitch"]
    g = df[feats].resample("1h")
    hourly = g.mean()
    counts = g.count()
    
    min_valid = 4   # minimum valid 10-minute values needed per hour (out of 6)
    hourly = hourly.where(counts >= min_valid)   # too few valid values -> NaN

    # Re-normalise the averaged direction vector so sin^2 + cos^2 = 1
    norm = np.sqrt(hourly["wind_dir_sin"] ** 2 + hourly["wind_dir_cos"] ** 2)
    hourly["wind_dir_sin"] /= norm
    hourly["wind_dir_cos"] /= norm

    # Filtering helpers (not predictors)
    hourly["n_valid"] = counts["power_kw"]
    hourly["downtime_intervals"] = df["downtime_flag"].resample("1h").sum()
    return hourly


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    in_path = Path(sys.argv[1])

    raw, turbine_id = read_greenbyte(in_path)
    n_raw = len(raw)
    df = remove_duplicate_rows(raw)
    df = mask_downtime(df)
    hourly = to_hourly(df)

    # Complete hourly grid over the file's period (744 hours for March)
    full_index = pd.date_range(df.index.min().floor("h"), df.index.max().floor("h"), freq="1h")
    hourly = hourly.reindex(full_index)
    hourly.index.name = "time"
    hourly = hourly.add_prefix(f"{turbine_id}_")

    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name(f"hourly_{turbine_id}.csv")
    hourly.to_csv(out_path, float_format="%.5f")

    power_col = f"{turbine_id}_power_kw"
    print(f"{in_path.name} ({turbine_id})")
    print(f"  raw rows: {n_raw}, unique 10-minute timestamps: {len(df)}")
    print(f"  10-minute intervals masked for downtime: {int(df['downtime_flag'].sum())}")
    print(f"  hourly rows: {len(hourly)}, hours with missing power: {int(hourly[power_col].isna().sum())}")
    print(f"  written to: {out_path}")


if __name__ == "__main__":
    main()