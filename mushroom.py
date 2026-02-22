import streamlit as st
import serial
import pandas as pd
import time
from datetime import datetime
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
import altair as alt

# ── Page config (must be first) ──────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Agri Monitor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: #111827 !important;
  color: #e5e7eb !important;
  font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] {
  background-color: #1f2937 !important;
  border-right: 1px solid #374151 !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p {
  color: #9ca3af !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}
h1, h2, h3 {
  font-family: 'Inter', sans-serif !important;
  color: #f9fafb !important;
  font-weight: 600 !important;
}
[data-testid="stMetric"] {
  background-color: #1f2937 !important;
  border: 1px solid #374151 !important;
  border-radius: 10px !important;
  padding: 20px 24px !important;
  box-shadow: 0 1px 3px rgba(0,0,0,0.3) !important;
}
[data-testid="stMetric"] label {
  font-family: 'Inter', sans-serif !important;
  color: #6b7280 !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}
[data-testid="stMetricValue"] {
  font-family: 'DM Mono', monospace !important;
  color: #f9fafb !important;
  font-size: 2rem !important;
}
[data-testid="stTabs"] [role="tablist"] {
  background: transparent !important;
  border-bottom: 1px solid #374151 !important;
}
[data-testid="stTabs"] button[role="tab"] {
  font-family: 'Inter', sans-serif !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  color: #6b7280 !important;
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  padding: 10px 20px !important;
}
[data-testid="stTabs"] button[role="tab"]:hover { color: #d1d5db !important; }
[data-testid="stTabs"] button[aria-selected="true"] {
  color: #10b981 !important;
  border-bottom-color: #10b981 !important;
}
.stButton > button, [data-testid="stDownloadButton"] > button {
  font-family: 'Inter', sans-serif !important;
  background-color: #10b981 !important;
  color: #111827 !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 13px !important;
  padding: 10px 20px !important;
}
.stButton > button:hover { background-color: #059669 !important; }
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div {
  background-color: #111827 !important;
  border: 1px solid #374151 !important;
  border-radius: 8px !important;
  color: #e5e7eb !important;
  font-size: 13px !important;
}
[data-testid="stSlider"] > div > div > div > div { background-color: #10b981 !important; }
.stSuccess { background-color: rgba(16,185,129,0.1) !important; border: 1px solid rgba(16,185,129,0.3) !important; border-radius: 8px !important; color: #6ee7b7 !important; }
.stWarning { background-color: rgba(245,158,11,0.1) !important; border: 1px solid rgba(245,158,11,0.3) !important; border-radius: 8px !important; color: #fcd34d !important; }
.stError   { background-color: rgba(239,68,68,0.1) !important;  border: 1px solid rgba(239,68,68,0.3) !important;  border-radius: 8px !important; color: #fca5a5 !important; }
.stInfo    { background-color: rgba(59,130,246,0.1) !important; border: 1px solid rgba(59,130,246,0.3) !important; border-radius: 8px !important; color: #93c5fd !important; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #111827; }
::-webkit-scrollbar-thumb { background: #374151; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌱 Smart Agriculture Monitor")
st.markdown('<p style="color:#6b7280; margin-top:-12px; font-size:14px;">Real-time environmental monitoring · Arduino + Streamlit</p>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    port      = st.text_input("Serial Port", value="/dev/cu.usbmodem1101")
    baud_rate = st.number_input("Baud Rate", value=9600)
    crop_type = st.selectbox("Crop Type", ["Mushrooms", "Tomatoes", "Wheat", "General"])

    optimal_ranges = {
        "Mushrooms": {"temp": (18, 24), "hum": (80, 95), "light": (0,    500)},
        "Tomatoes":  {"temp": (21, 27), "hum": (60, 80), "light": (2000, 5000)},
        "Wheat":     {"temp": (15, 25), "hum": (50, 70), "light": (3000, 6000)},
        "General":   {"temp": (20, 30), "hum": (40, 80), "light": (1000, 4000)},
    }

    st.markdown("---")
    st.markdown("### 🤖 AI Settings")
    anomaly_sensitivity = st.slider("Anomaly Sensitivity", 0.01, 0.20, 0.05)
    forecast_horizon    = st.number_input("Forecast Horizon (min)", value=30, step=5)

    st.markdown("---")
    st.markdown("### 🔄 Auto-Refresh")
    auto_refresh = st.toggle("Enable Auto-Refresh (2s)", value=True)

    r = optimal_ranges[crop_type]
    st.markdown("---")
    st.markdown("**Target Ranges**")
    st.markdown(f"""
<div style="background:#111827; border:1px solid #374151; border-radius:8px; padding:12px;
            font-family:'DM Mono',monospace; font-size:12px; line-height:2.2; color:#9ca3af;">
  🌡 Temp &nbsp;&nbsp;&nbsp;<span style="color:#10b981;">{r['temp'][0]}–{r['temp'][1]} °C</span><br>
  💧 Humid &nbsp;&nbsp;<span style="color:#10b981;">{r['hum'][0]}–{r['hum'][1]} %</span><br>
  ☀ Light &nbsp;&nbsp;&nbsp;<span style="color:#10b981;">{r['light'][0]}–{r['light'][1]} lx</span>
</div>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "data" not in st.session_state:
    st.session_state.data = pd.DataFrame(
        columns=["Time", "Temperature", "Humidity", "Light", "Status"]
    )
if "connected" not in st.session_state:
    st.session_state.connected = False

# ── Arduino connection ────────────────────────────────────────────────────────
if not st.session_state.connected:
    try:
        ser = serial.Serial(port, baud_rate, timeout=1)
        st.session_state.ser = ser
        st.session_state.connected = True
    except Exception as e:
        st.error(f"❌ Cannot connect to Arduino: {e}")
        st.stop()

# ── Read ONE line per rerun (fixes the lag — no while loop!) ──────────────────
try:
    line   = st.session_state.ser.readline().decode().strip()
    values = line.split(",")
    if len(values) == 4:
        temp   = float(values[0])
        hum    = float(values[1])
        light  = int(values[2])
        status = values[3].strip()
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        new_row = pd.DataFrame(
            [[time_str, temp, hum, light, status]],
            columns=st.session_state.data.columns,
        )
        st.session_state.data = pd.concat(
            [st.session_state.data, new_row], ignore_index=True
        ).tail(500)  # cap at 500 rows

        st.session_state.data.to_csv("data_log.csv", index=False)
        st.session_state.last = {
            "temp": temp, "hum": hum, "light": light,
            "status": status, "time": time_str
        }
except Exception:
    pass

# ── Helpers ───────────────────────────────────────────────────────────────────
def health_score(temp, hum, light, status, ranges):
    score = 100
    if not (ranges["temp"][0]  <= temp  <= ranges["temp"][1]):  score -= 30
    if not (ranges["hum"][0]   <= hum   <= ranges["hum"][1]):   score -= 30
    if not (ranges["light"][0] <= light <= ranges["light"][1]): score -= 20
    if status == "WARN":       score -= 10
    elif status == "CRITICAL": score -= 30
    return max(0, score)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#1a2332",
    font=dict(family="Inter", color="#9ca3af", size=11),
    xaxis=dict(gridcolor="#374151", linecolor="#374151", tickcolor="#374151"),
    yaxis=dict(gridcolor="#374151", linecolor="#374151", tickcolor="#374151"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#374151"),
    margin=dict(l=40, r=20, t=48, b=40),
)

def param_card(label, value, unit, lo, hi, icon):
    val_f     = float(value)
    in_range  = lo <= val_f <= hi
    color     = "#10b981" if in_range else "#ef4444"
    pct       = min(100, max(0, ((val_f - lo) / max(hi - lo, 1)) * 100))
    disp      = f"{val_f:.1f}" if isinstance(value, float) else str(value)
    st.markdown(f"""
<div style="background:#1f2937; border:1px solid #374151; border-radius:10px;
            padding:16px 20px; margin-bottom:10px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
    <span style="font-size:13px; font-weight:500; color:#9ca3af;">{icon} {label}</span>
    <span style="font-family:'DM Mono',monospace; font-size:1.3rem; font-weight:500; color:{color};">
      {disp}<span style="font-size:11px; color:#6b7280; margin-left:4px;">{unit}</span>
    </span>
  </div>
  <div style="background:#374151; border-radius:99px; height:5px;">
    <div style="width:{pct:.1f}%; height:100%; border-radius:99px; background:{color};"></div>
  </div>
  <div style="display:flex; justify-content:space-between; margin-top:4px;
              font-size:11px; color:#4b5563;">
    <span>{lo} {unit}</span><span>{hi} {unit}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "📈 Charts", "🤖 AI Insights", "🗂 Data Log"])

# ─── TAB 1 · DASHBOARD ───────────────────────────────────────────────────────
with tab1:
    last = st.session_state.get("last")
    if not last:
        st.info("⏳ Waiting for first sensor reading...")
    else:
        temp, hum, light, status = last["temp"], last["hum"], last["light"], last["status"]
        ranges = optimal_ranges[crop_type]
        score  = health_score(temp, hum, light, status, ranges)
        sc     = "#10b981" if score >= 80 else "#f59e0b" if score >= 50 else "#ef4444"
        label  = "Optimal" if score >= 80 else "Caution" if score >= 50 else "Critical"

        # KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌡 Temperature (°C)", f"{temp:.1f}")
        c2.metric("💧 Humidity (%)",      f"{hum:.1f}")
        c3.metric("☀ Light (lux)",        light)
        c4.metric("🏆 Health Score",       f"{score}/100")

        # Color progress bar
        st.markdown(f"""
<div style="background:#374151; border-radius:99px; height:7px; margin:10px 0 6px;">
  <div style="width:{score}%; height:100%; border-radius:99px; background:{sc};"></div>
</div>
""", unsafe_allow_html=True)

        if score >= 80: st.success(f"✅ Optimal conditions for {crop_type}.")
        elif score >= 50: st.warning(f"⚠️ Moderate conditions — review parameters for {crop_type}.")
        else: st.error(f"🚨 Critical — immediate action needed for {crop_type}!")

        st.markdown("---")

        left, right = st.columns([3, 2])
        with left:
            param_card("Temperature",     temp,  "°C", ranges["temp"][0],  ranges["temp"][1],  "🌡")
            param_card("Humidity",        hum,   "%",  ranges["hum"][0],   ranges["hum"][1],   "💧")
            param_card("Light Intensity", float(light), "lx", ranges["light"][0], ranges["light"][1], "☀")

        with right:
            st.markdown(f"""
<div style="background:#1f2937; border:1px solid #374151; border-radius:10px;
            padding:28px 20px; text-align:center;">
  <div style="font-size:12px; font-weight:500; color:#6b7280; letter-spacing:0.05em;
              text-transform:uppercase; margin-bottom:14px;">Health Index</div>
  <div style="font-family:'DM Mono',monospace; font-size:4rem; font-weight:500;
              color:{sc}; line-height:1;">{score}</div>
  <div style="font-size:12px; color:#6b7280; margin:5px 0 18px;">/100</div>
  <div style="background:#374151; height:6px; border-radius:99px; margin:0 8px 14px;">
    <div style="width:{score}%; height:100%; border-radius:99px; background:{sc};"></div>
  </div>
  <div style="font-size:13px; font-weight:600; color:{sc};">{label}</div>
  <div style="font-size:11px; color:#4b5563; margin-top:10px; font-family:'DM Mono',monospace;">
    {last['time']}
  </div>
</div>
""", unsafe_allow_html=True)



# ─── TAB 2 · CHARTS ──────────────────────────────────────────────────────────
with tab2:
    if st.session_state.data.empty:
        st.info("⏳ No data yet.")
    else:
        df = st.session_state.data.copy()
        df["Time"] = pd.to_datetime(df["Time"])
        df = df.set_index("Time")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df["Temperature"], name="Temperature",
                                  line=dict(color="#10b981", width=2),
                                  fill="tozeroy", fillcolor="rgba(16,185,129,0.08)"))
        fig.add_trace(go.Scatter(x=df.index, y=df["Humidity"], name="Humidity",
                                  line=dict(color="#3b82f6", width=2),
                                  fill="tozeroy", fillcolor="rgba(59,130,246,0.08)", yaxis="y2"))
        fig.update_layout(**PLOTLY_LAYOUT, title="Temperature & Humidity", height=320,
                          yaxis2=dict(overlaying="y", side="right",
                                      gridcolor="rgba(0,0,0,0)", linecolor="#374151"))
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df.index, y=df["Light"], name="Light",
                                   line=dict(color="#f59e0b", width=2),
                                   fill="tozeroy", fillcolor="rgba(245,158,11,0.08)"))
        fig2.update_layout(**PLOTLY_LAYOUT, title="Light Intensity (lux)", height=260)
        st.plotly_chart(fig2, use_container_width=True)

        corr = df[["Temperature", "Humidity", "Light"]].corr()
        heat = go.Figure(data=go.Heatmap(
            z=corr.values, x=["Temp","Humidity","Light"], y=["Temp","Humidity","Light"],
            colorscale=[[0,"#1f2937"],[0.5,"#374151"],[1,"#10b981"]],
            showscale=True,
            text=[[f"{v:.2f}" for v in row] for row in corr.values],
            texttemplate="%{text}",
        ))
        heat.update_layout(**PLOTLY_LAYOUT, title="Sensor Correlation", height=280)
        st.plotly_chart(heat, use_container_width=True)

# ─── TAB 3 · AI INSIGHTS ─────────────────────────────────────────────────────
with tab3:
    if len(st.session_state.data) < 10:
        st.info(f"⏳ Collecting data... ({len(st.session_state.data)}/10 readings needed)")
    else:
        df     = st.session_state.data.copy()
        df["Time"] = pd.to_datetime(df["Time"])
        df     = df.set_index("Time")
        num_df = df[["Temperature","Humidity","Light"]]

        model  = IsolationForest(contamination=anomaly_sensitivity, random_state=42)
        preds  = model.fit_predict(num_df)
        anom_df = num_df[preds == -1]

        a1, a2 = st.columns(2)
        with a1:
            if anom_df.empty: st.success(f"✅ No anomalies in {len(num_df)} readings.")
            else:
                st.warning(f"⚠️ {len(anom_df)} anomalous readings detected.")
                st.dataframe(anom_df, use_container_width=True)
        with a2:
            st.metric("Total Readings", len(st.session_state.data))
            st.metric("Anomalies Found", len(anom_df))

        st.markdown("---")
        st.subheader("📉 Trend Forecast")
        param     = st.selectbox("Parameter", ["Temperature","Humidity","Light"])
        vals      = num_df[param].values.reshape(-1,1)
        t_arr     = np.arange(len(vals)).reshape(-1,1)
        reg       = LinearRegression().fit(t_arr, vals)
        fut_t     = np.arange(len(vals), len(vals) + forecast_horizon // 2).reshape(-1,1)
        forecast  = reg.predict(fut_t)

        f_df = pd.DataFrame({
            "Time": pd.date_range(start=df.index[-1], periods=forecast_horizon//2+1, freq="2min")[1:],
            param:  forecast.flatten(),
        })
        combined = pd.concat([
            df.reset_index()[["Time",param]].assign(Type="Historical"),
            f_df.assign(Type="Forecast"),
        ])
        chart = alt.Chart(combined).mark_line(strokeWidth=2).encode(
            x=alt.X("Time:T", axis=alt.Axis(labelColor="#9ca3af", gridColor="#374151",
                                              domainColor="#374151", labelFont="Inter")),
            y=alt.Y(param,    axis=alt.Axis(labelColor="#9ca3af", gridColor="#374151",
                                              domainColor="#374151", labelFont="Inter")),
            color=alt.Color("Type", scale=alt.Scale(
                domain=["Historical","Forecast"], range=["#10b981","#f59e0b"])),
            tooltip=["Time", param, "Type"],
        ).properties(height=300, background="transparent").configure_view(
            stroke="#374151"
        ).configure_legend(labelFont="Inter", labelColor="#9ca3af").interactive()
        st.altair_chart(chart, use_container_width=True)

        ranges = optimal_ranges[crop_type]
        lt, lh, ll = num_df.iloc[-1]
        recs = []
        if lt > ranges["temp"][1]: recs.append("🌡 Temperature too high — improve ventilation.")
        if lt < ranges["temp"][0]: recs.append("🌡 Temperature too low — activate heating.")
        if lh < ranges["hum"][0]:  recs.append("💧 Humidity too low — run misting system.")
        if lh > ranges["hum"][1]:  recs.append("💧 Humidity too high — increase airflow.")
        if ll < ranges["light"][0]: recs.append("☀ Light too low — add supplemental lighting.")
        if ll > ranges["light"][1]: recs.append("☀ Light too high — apply shading.")

        st.markdown("---")
        st.subheader("💡 Recommendations")
        for r in recs: st.warning(r)
        if not recs: st.success("✅ All parameters within optimal range. No action needed.")

# ─── TAB 4 · DATA LOG ────────────────────────────────────────────────────────
with tab4:
    if st.session_state.data.empty:
        st.info("⏳ No data logged yet.")
    else:
        st.dataframe(st.session_state.data, use_container_width=True, height=420)
        st.download_button(
            label="⬇ Download CSV",
            data=st.session_state.data.to_csv(index=False),
            file_name="agri_monitor_log.csv",
            mime="text/csv",
        )

# ─── AUTO-REFRESH TRIGGER ────────────────────────────────────────────────────
# Placed at the very end so all tabs render fully before rerun
if auto_refresh:
    time.sleep(2)
    st.rerun()