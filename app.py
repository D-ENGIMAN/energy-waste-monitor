"""Home Energy Waste Monitor - web version (Streamlit)."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from energy_monitor import (
    NIGHT_HOURS, add_features, daily_summary, detect_anomalies,
    find_drift, generate_sample_data, load_csv, phantom_load,
)

st.set_page_config(page_title="Home Energy Waste Monitor", page_icon="⚡", layout="wide")
st.title("⚡ Home Energy Waste Monitor")
st.write(
    "Upload your electricity usage and our AI will find **hidden waste**: "
    "appliances left on overnight, strange spikes, and usage that is slowly creeping up."
)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Your data")
    uploaded = st.file_uploader("Meter data (CSV)", type="csv")
    unit = st.radio("Usage column unit", ["kWh", "Wh"], horizontal=True)
    rate = st.number_input("Price per kWh ($)", 0.01, 2.00, 0.14, 0.01)
    sensitivity = st.slider("AI sensitivity", 1, 10, 4,
                            help="Higher = flags more usage as unusual")
    st.caption("Get your CSV from your utility's website "
               "(look for 'Download my data' or 'Green Button'). "
               "Your file is processed in memory and is not stored.")

# ---------------- Load data ----------------
if uploaded is not None:
    try:
        raw = load_csv(uploaded, unit.lower())
    except Exception as e:
        st.error(f"Could not read that file: {e}")
        st.stop()
else:
    st.info("No file uploaded yet, so you're seeing **simulated data** from a fake home with hidden waste.")
    raw = generate_sample_data()

df = add_features(raw, rate)
df = detect_anomalies(df, contamination=sensitivity / 100)
daily = daily_summary(df)
nightly = phantom_load(df)

# ---------------- Summary ----------------
wasted = df.loc[df["anomaly"], "vs_typical"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest day", f"{daily['kwh'].iloc[-1]:.1f} kWh", f"${daily['cost'].iloc[-1]:.2f}", delta_color="off")
c2.metric("Average per day", f"{daily['kwh'].mean():.1f} kWh", f"${daily['cost'].mean():.2f}", delta_color="off")
c3.metric("Projected 30-day bill", f"${daily['cost'].mean() * 30:.2f}")
c4.metric("Flagged waste", f"{wasted:.1f} kWh", f"${wasted * rate:.2f}", delta_color="inverse")

# ---------------- Alerts ----------------
st.subheader("🚨 Alerts")
alerts = []
typical_night = nightly.median()
overnight_days = set()
for d, val in nightly.items():
    if val > typical_night * 1.8 and val - typical_night > 0.2:
        extra = (val - typical_night) * len(NIGHT_HOURS)
        overnight_days.add(d)
        alerts.append(f"**{d}:** overnight usage was {val:.2f} kWh/hr vs your normal "
                      f"{typical_night:.2f}. Something was left on (~${extra * rate:.2f} wasted).")
for d, g in df[df["anomaly"]].groupby("date"):
    if d in overnight_days:
        continue
    hours = ", ".join(f"{h}:00" for h in sorted(g["hour"].unique()))
    extra = g["vs_typical"].sum()
    alerts.append(f"**{d}:** unusual spike around {hours} (+{extra:.1f} kWh, ~${extra * rate:.2f} extra).")
drift = find_drift(daily)
if drift and drift[2] > 8:
    alerts.append(f"**Usage is creeping up:** last 7 days averaged {drift[0]:.1f} kWh/day, "
                  f"{drift[2]:.0f}% more than the week before ({drift[1]:.1f}). "
                  "An appliance may be getting less efficient.")
if alerts:
    for a in alerts:
        st.warning(a)
else:
    st.success("No unusual usage found. Nice work!")

# ---------------- Charts ----------------
st.subheader("📊 Your usage")
left, right = st.columns(2)

with left:
    st.markdown("**Daily usage (kWh)**")
    st.bar_chart(daily["kwh"])
with right:
    st.markdown("**Overnight 'always-on' load (kWh per hour, 12-5 AM)**")
    st.line_chart(nightly)

fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(df["timestamp"], df["kwh"], color="#999", linewidth=0.8, label="Hourly usage")
bad = df[df["anomaly"]]
ax.scatter(bad["timestamp"], bad["kwh"], color="red", s=20, label="AI flagged", zorder=3)
ax.set_ylabel("kWh per hour")
ax.legend()
st.markdown("**Hourly usage with AI-flagged waste**")
st.pyplot(fig)

fig2, ax2 = plt.subplots(figsize=(11, 4))
pivot = df.pivot_table(index="date", columns="hour", values="kwh")
im = ax2.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
ax2.set_xlabel("Hour of day")
ax2.set_ylabel("Day (oldest at top)")
fig2.colorbar(im, ax=ax2, label="kWh")
st.markdown("**When do you use energy?**")
st.pyplot(fig2)

with st.expander("How does the AI work?"):
    st.write(
        "We learn what a normal hour looks like for your home, then use an "
        "**Isolation Forest** machine learning model to find hours that don't fit. "
        "We only flag *high* usage, since low usage isn't waste. We also track the "
        "overnight baseline and week-over-week trend to catch problems that are "
        "easy to miss on a bill."
    )
