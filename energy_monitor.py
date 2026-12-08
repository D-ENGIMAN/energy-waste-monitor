#!/usr/bin/env python3
"""
Home Energy Waste Monitor
-------------------------
Tracks daily kWh and cost, uses machine learning (Isolation Forest) to find
unusual usage, and flags hidden waste such as high overnight "phantom" load
or slow upward drift in usage.

Usage:
    python energy_monitor.py                      # run with simulated data
    python energy_monitor.py --csv my_data.csv    # use your own data
    python energy_monitor.py --rate 0.16          # set your price per kWh

Real data: download your usage from your utility's website (look for
"Download my data" or "Green Button") and pass the file with --csv. The loader
finds the date/time and usage columns automatically and accepts hourly,
30-minute and 15-minute readings. Use --unit wh if your file is in Wh.

Install:  pip install pandas numpy matplotlib scikit-learn
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # lets the script save charts without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

NIGHT_HOURS = [0, 1, 2, 3, 4, 5]  # hours used to estimate "always on" baseline load


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def generate_sample_data(days=30, seed=42):
    """Make realistic hourly data with a few hidden problems planted in it."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=days)
    idx = pd.date_range(start=start, periods=days * 24, freq="h")  # full days only
    hour = idx.hour.values

    base = 0.25  # fridge, router, standby devices
    morning = 0.9 * np.exp(-((hour - 7) ** 2) / 4)
    evening = 1.6 * np.exp(-((hour - 19) ** 2) / 6)
    kwh = base + morning + evening + rng.normal(0, 0.05, len(idx))

    day_num = np.arange(len(idx)) // 24

    # Problem 1: a device left on overnight for a few nights (hidden waste)
    for d in (days - 9, days - 8, days - 7, days - 2):
        mask = (day_num == d) & (hour >= 0) & (hour <= 5)
        kwh[mask] += 0.9

    # Problem 2: a one-time huge spike (e.g. oven or heater left on)
    kwh[(day_num == days - 15) & (hour >= 13) & (hour <= 16)] += 2.2

    # Problem 3: slow drift upward in the last 10 days (failing appliance)
    drift = np.clip(day_num - (days - 10), 0, None) * 0.025
    kwh += drift

    return pd.DataFrame({"timestamp": idx, "kwh": np.clip(kwh, 0.05, None)})


def load_csv(path, unit=None):
    """
    Load real meter data from a CSV file or web link. Works with most utility
    exports (including "Green Button" CSVs):
      - one column with date+time, OR separate date and time/hour columns
      - one usage column (kWh by default; use --unit wh if it is in Wh)
      - hourly, 30-minute or 15-minute readings (converted to hourly)
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c: c.lower() for c in df.columns}

    # ---- find the usage column -----------------------------------------
    keys = ["kwh", "usage", "consumption", "energy", "wh", "value", "kw"]
    usage_col = None
    for k in keys:
        for c, l in low.items():
            if k in l and pd.api.types.is_numeric_dtype(df[c]):
                usage_col = c
                break
        if usage_col:
            break
    if usage_col is None:
        raise ValueError(f"Could not find a usage column in: {list(df.columns)}")

    # ---- build timestamps ----------------------------------------------
    ts_col = next((c for c, l in low.items()
                   if l in ("timestamp", "datetime", "date time", "date/time")), None)
    if ts_col:
        ts = pd.to_datetime(df[ts_col])
    else:
        date_col = next((c for c, l in low.items() if "date" in l), None)
        if date_col is None:
            raise ValueError("Could not find a date or timestamp column.")
        time_col = next((c for c, l in low.items()
                         if c != date_col and ("time" in l or "hour" in l or l == "start")), None)
        dates = pd.to_datetime(df[date_col])
        if time_col is None:
            ts = dates
        elif pd.api.types.is_numeric_dtype(df[time_col]):
            hrs = df[time_col].astype(float)
            if hrs.max() >= 24:  # hours numbered 1-24 instead of 0-23
                hrs = hrs - 1
            ts = dates.dt.normalize() + pd.to_timedelta(hrs, unit="h")
        else:
            ts = pd.to_datetime(dates.dt.strftime("%Y-%m-%d") + " " + df[time_col].astype(str))

    # ---- units ---------------------------------------------------------
    name = low[usage_col]
    if unit is None:
        unit = "wh" if ("wh" in name and "kwh" not in name) else "kwh"
    kwh = df[usage_col].astype(float) / (1000 if unit == "wh" else 1)

    out = pd.DataFrame({"timestamp": ts, "kwh": kwh}).dropna()
    # Convert 15/30-minute readings to hourly totals
    out = out.set_index("timestamp").resample("h")["kwh"].sum(min_count=1).dropna().reset_index()

    # Drop a partial last day so it doesn't look like a super low-usage day
    counts = out.groupby(out["timestamp"].dt.date)["kwh"].transform("count")
    if counts.iloc[-1] < 24:
        out = out[out["timestamp"].dt.date != out["timestamp"].dt.date.iloc[-1]]
    if len(out) < 48:
        raise ValueError("Need at least 2 full days of data.")
    print(f"Loaded {len(out)} hourly readings "
          f"({out['timestamp'].min().date()} to {out['timestamp'].max().date()}), "
          f"using column '{usage_col}' as {unit.upper()}.\n")
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------
# 2. Analysis
# ----------------------------------------------------------------------
def add_features(df, rate):
    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["cost"] = df["kwh"] * rate
    # What is "normal" for this hour of the day in this home?
    typical = df.groupby("hour")["kwh"].transform("median")
    df["vs_typical"] = df["kwh"] - typical
    return df


def detect_anomalies(df, contamination=0.03):
    """Isolation Forest learns what normal looks like and flags outliers."""
    features = df[["hour", "kwh", "vs_typical"]].values
    model = IsolationForest(contamination=contamination, random_state=0)
    df = df.copy()
    df["anomaly"] = model.fit_predict(features) == -1
    # Only keep anomalies that are HIGH usage (low usage is not waste)
    df["anomaly"] &= df["vs_typical"] > 0.3
    return df


def daily_summary(df):
    daily = df.groupby("date").agg(kwh=("kwh", "sum"), cost=("cost", "sum"))
    return daily


def phantom_load(df):
    """Estimate always-on power: average kWh during the quietest hours."""
    night = df[df["hour"].isin(NIGHT_HOURS)]
    nightly = night.groupby("date")["kwh"].mean()
    return nightly


def find_drift(daily):
    """Compare the last 7 days against the 7 days before that."""
    if len(daily) < 14:
        return None
    recent = daily["kwh"].iloc[-7:].mean()
    before = daily["kwh"].iloc[-14:-7].mean()
    change = (recent - before) / before * 100
    return recent, before, change


# ----------------------------------------------------------------------
# 3. Report
# ----------------------------------------------------------------------
def print_report(df, daily, nightly, rate):
    line = "=" * 60
    print(line)
    print("  HOME ENERGY WASTE REPORT")
    print(line)

    today = daily.iloc[-1]
    print(f"\nLatest day ({daily.index[-1]}):")
    print(f"  Usage: {today['kwh']:.1f} kWh   Cost: ${today['cost']:.2f}")
    print(f"\nAverage per day: {daily['kwh'].mean():.1f} kWh  (${daily['cost'].mean():.2f})")
    print(f"Projected 30-day bill: ${daily['cost'].mean() * 30:.2f}  (at ${rate:.2f}/kWh)")

    # --- Alerts -----------------------------------------------------------
    print("\n" + "-" * 60)
    print("  ALERTS")
    print("-" * 60)
    alerts = 0

    # Phantom/overnight load
    typical_night = nightly.median()
    for d, val in nightly.items():
        if val > typical_night * 1.8 and val - typical_night > 0.2:
            extra_kwh = (val - typical_night) * len(NIGHT_HOURS)
            print(
                f"  [!] {d}: overnight usage was {val:.2f} kWh/hr vs your normal "
                f"{typical_night:.2f}. Something was left on "
                f"(~${extra_kwh * rate:.2f} wasted)."
            )
            alerts += 1

    # Spikes from the ML model
    spikes = df[df["anomaly"]]
    for d, group in spikes.groupby("date"):
        if nightly.get(d, 0) > typical_night * 1.8:
            continue  # already reported as an overnight problem
        extra = group["vs_typical"].sum()
        hours = ", ".join(f"{h}:00" for h in sorted(group["hour"].unique()))
        print(
            f"  [!] {d}: unusual spike around {hours} "
            f"(+{extra:.1f} kWh, ~${extra * rate:.2f} extra)."
        )
        alerts += 1

    # Upward drift
    drift = find_drift(daily)
    if drift:
        recent, before, change = drift
        if change > 8:
            print(
                f"  [!] Usage is creeping up: last 7 days averaged {recent:.1f} kWh/day, "
                f"{change:.0f}% more than the week before ({before:.1f}). "
                "An appliance may be getting less efficient."
            )
            alerts += 1

    if alerts == 0:
        print("  No unusual usage found. Nice work!")

    # --- Money-saving summary ------------------------------------------------
    wasted = df.loc[df["anomaly"], "vs_typical"].sum()
    print("\n" + "-" * 60)
    print(f"  Flagged extra usage: {wasted:.1f} kWh  ->  about ${wasted * rate:.2f}")
    print("-" * 60)


# ----------------------------------------------------------------------
# 4. Charts
# ----------------------------------------------------------------------
def make_dashboard(df, daily, nightly, rate, out_file):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle("Home Energy Dashboard", fontsize=18, fontweight="bold")

    # Daily kWh and cost
    ax = axes[0, 0]
    dates = pd.to_datetime(daily.index)
    ax.bar(dates, daily["kwh"], color="#4C9AFF")
    ax.set_title("Daily usage (kWh)")
    ax.set_ylabel("kWh")
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim()[0] * rate, ax.get_ylim()[1] * rate)
    ax2.set_ylabel("Cost ($)")
    ax.tick_params(axis="x", rotation=30)

    # Hourly timeline with anomalies
    ax = axes[0, 1]
    ax.plot(df["timestamp"], df["kwh"], color="#999999", linewidth=0.8, label="Hourly usage")
    bad = df[df["anomaly"]]
    ax.scatter(bad["timestamp"], bad["kwh"], color="red", s=22, label="AI flagged", zorder=3)
    ax.set_title("Hourly usage with AI-flagged waste")
    ax.set_ylabel("kWh per hour")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)

    # Heatmap: day vs hour
    ax = axes[1, 0]
    pivot = df.pivot_table(index="date", columns="hour", values="kwh")
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_title("When do you use energy? (day vs hour)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day (oldest at top)")
    fig.colorbar(im, ax=ax, label="kWh")

    # Overnight baseline
    ax = axes[1, 1]
    ax.plot(pd.to_datetime(nightly.index), nightly.values, marker="o", color="#2E8B57")
    ax.axhline(nightly.median(), color="gray", linestyle="--", label="Normal baseline")
    ax.set_title("Overnight 'always-on' load (hidden waste detector)")
    ax.set_ylabel("kWh per hour (12-5 AM)")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_file, dpi=130)
    print(f"\nDashboard saved to: {out_file}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Home Energy Waste Monitor")
    parser.add_argument("--csv", help="CSV file or web link with your meter data")
    parser.add_argument("--unit", choices=["kwh", "wh"], help="unit of the usage column")
    parser.add_argument("--rate", type=float, default=0.14, help="price per kWh in dollars")
    parser.add_argument("--out", default="energy_dashboard.png", help="dashboard image file")
    args = parser.parse_args()

    if args.csv:
        raw = load_csv(args.csv, args.unit)
    else:
        print("No CSV given, using simulated data (a fake home with hidden waste).\n")
        raw = generate_sample_data()

    df = add_features(raw, args.rate)
    df = detect_anomalies(df)
    daily = daily_summary(df)
    nightly = phantom_load(df)

    print_report(df, daily, nightly, args.rate)
    make_dashboard(df, daily, nightly, args.rate, args.out)


if __name__ == "__main__":
    main()
