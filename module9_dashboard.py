#!/usr/bin/env python3
"""
=============================================================================
MODULE 9 — STREAMLIT DASHBOARD
Remote Patient Monitoring System | Live Monitoring UI
=============================================================================

Real-time patient monitoring dashboard.

Features:
  • Live vital sign plots (HR, RR, Temperature) with rolling 60-reading window
  • MEWS band indicators per vital with colour coding
  • Escalation level gauge (0–4) with clinical label
  • Alert history table
  • Cooperative confidence score
  • Subject selector (switch between CSV subjects)

Run:
  pip install streamlit plotly
  streamlit run module9_dashboard.py
  streamlit run module9_dashboard.py -- --model_dir output/models
  streamlit run module9_dashboard.py -- --csv output/module1_outputs/ppg_dalia_S1.csv

If running with API backend:
  streamlit run module9_dashboard.py -- --api http://localhost:8000
=============================================================================
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

# Streamlit import check
try:
    import streamlit as st
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _ST_OK = True
except ImportError:
    _ST_OK = False

# =============================================================================
# PAGE CONFIG  (must be first Streamlit call)
# =============================================================================

if _ST_OK:
    st.set_page_config(
        page_title="RPM — Multi-Agent DRL Monitor",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

WINDOW = 60          # readings to show in live plots
REFRESH_MS = 1000    # dashboard refresh interval

LEVEL_COLOURS = {
    0: "#2ecc71",   # green
    1: "#f1c40f",   # yellow
    2: "#e67e22",   # orange
    3: "#e74c3c",   # red
    4: "#8e1a1a",   # dark red
}
LEVEL_LABELS = {
    0: "NORMAL",
    1: "LOW CONCERN",
    2: "MODERATE",
    3: "HIGH — ESCALATE",
    4: "CRITICAL",
}


# =============================================================================
# SESSION STATE HELPERS
# =============================================================================

def init_state():
    defaults = {
        "hr_vals":   deque(maxlen=WINDOW),
        "rr_vals":   deque(maxlen=WINDOW),
        "temp_vals": deque(maxlen=WINDOW),
        "levels":    deque(maxlen=WINDOW),
        "mews_vals": deque(maxlen=WINDOW),
        "alerts":    [],          # alert history list
        "reading_count": 0,
        "last_decision": None,
        "engine": None,
        "fusion":  None,
        "streamer": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def load_engine(model_dir: str, device: str = "cpu"):
    if st.session_state.engine is None:
        from module5_inference_engine import RPMInferenceEngine
        from module6_alert_fusion import AlertFusionLayer
        st.session_state.engine = RPMInferenceEngine(model_dir=model_dir, device=device)
        st.session_state.fusion  = AlertFusionLayer()


def get_next_reading(csv_path: Optional[str] = None):
    """Get the next reading from CSV replay or synthetic generator."""
    if "streamer_iter" not in st.session_state or st.session_state.streamer_iter is None:
        if csv_path:
            from module7_data_ingestion import CSVReplayStreamer
            s = CSVReplayStreamer(csv_path, rate_hz=999, loop=True)
        else:
            from module7_data_ingestion import SyntheticStreamer
            s = SyntheticStreamer(rate_hz=999)
        st.session_state.streamer_iter = iter(s)
    return next(st.session_state.streamer_iter)


def process_reading(reading: dict) -> dict:
    vitals = {
        "heart_rate":       reading["heart_rate"],
        "respiration_rate": reading["respiration_rate"],
        "temperature_c":    reading["temperature_c"],
    }
    result   = st.session_state.engine.predict(vitals)
    decision = st.session_state.fusion.evaluate(result)

    # Update rolling buffers
    st.session_state.hr_vals.append(vitals["heart_rate"])
    st.session_state.rr_vals.append(vitals["respiration_rate"])
    st.session_state.temp_vals.append(vitals["temperature_c"])
    st.session_state.levels.append(decision.escalation_level)
    st.session_state.mews_vals.append(decision.composite_mews)
    st.session_state.reading_count += 1
    st.session_state.last_decision = decision

    if decision.patient_alert:
        st.session_state.alerts.append({
            "time":    time.strftime("%H:%M:%S"),
            "reading": st.session_state.reading_count,
            "level":   decision.escalation_level,
            "label":   LEVEL_LABELS[decision.escalation_level],
            "vitals":  ", ".join(decision.alert_vitals),
            "rule":    decision.triggered_rule,
        })

    return decision


# =============================================================================
# CHART BUILDERS
# =============================================================================

def build_vitals_chart():
    hrs   = list(st.session_state.hr_vals)
    rrs   = list(st.session_state.rr_vals)
    temps = list(st.session_state.temp_vals)
    x     = list(range(len(hrs)))

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=("Heart Rate (bpm)", "Respiration Rate (br/min)", "Temperature (°C)"),
        vertical_spacing=0.08,
    )

    fig.add_trace(go.Scatter(x=x, y=hrs, mode="lines", name="HR",
                             line=dict(color="#3498db", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=rrs, mode="lines", name="RR",
                             line=dict(color="#2ecc71", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=temps, mode="lines", name="Temp",
                             line=dict(color="#e74c3c", width=2)), row=3, col=1)

    # Normal range bands
    if hrs:
        fig.add_hrect(y0=51,  y1=100, row=1, col=1,
                      fillcolor="rgba(46,204,113,0.08)", line_width=0)
        fig.add_hrect(y0=15,  y1=20,  row=2, col=1,
                      fillcolor="rgba(46,204,113,0.08)", line_width=0)
        fig.add_hrect(y0=33.0, y1=35.5, row=3, col=1,
                      fillcolor="rgba(46,204,113,0.08)", line_width=0)

    fig.update_layout(
        height=380, showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(200,200,200,0.2)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.2)")
    return fig


def build_gauge(level: int):
    colour = LEVEL_COLOURS[level]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=level,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Escalation Level", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 4], "tickvals": [0,1,2,3,4]},
            "bar":  {"color": colour},
            "steps": [
                {"range": [0,1], "color": "#2ecc71"},
                {"range": [1,2], "color": "#f1c40f"},
                {"range": [2,3], "color": "#e67e22"},
                {"range": [3,4], "color": "#e74c3c"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.8,
                "value": level,
            },
        },
        number={"font": {"size": 36, "color": colour}},
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# =============================================================================
# MAIN DASHBOARD
# =============================================================================

def main_dashboard(model_dir: str, csv_path: Optional[str], device: str):
    init_state()
    load_engine(model_dir, device)

    # ── Header ─────────────────────────────────────────────────────────
    st.markdown("## 🏥 Remote Patient Monitoring — Multi-Agent DRL")
    st.markdown("---")

    # ── Sidebar ────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        refresh_interval = st.slider("Refresh interval (ms)", 200, 3000, REFRESH_MS, 100)

        if csv_path:
            st.info(f"📂 Source: {Path(csv_path).name}")
        else:
            st.info("📊 Source: Synthetic generator")

        st.markdown("---")
        st.markdown("**MEWS Escalation Levels**")
        for lvl, lbl in LEVEL_LABELS.items():
            colour = LEVEL_COLOURS[lvl]
            st.markdown(
                f'<span style="color:{colour}">■</span> **{lvl}** — {lbl}',
                unsafe_allow_html=True,
            )
        st.markdown("---")
        st.caption("Model: PPG-DaLiA + WESAD pooled DQN agents")
        st.caption(f"Readings: {st.session_state.reading_count}")

    # ── Top metrics row ────────────────────────────────────────────────
    reading = get_next_reading(csv_path)
    decision = process_reading(reading)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("❤️ Heart Rate",
                f"{reading['heart_rate']:.1f} bpm",
                delta=None)
    col2.metric("🫁 Resp. Rate",
                f"{reading['respiration_rate']:.1f} br/min")
    col3.metric("🌡️ Temperature",
                f"{reading['temperature_c']:.2f} °C")
    col4.metric("📊 Composite MEWS",
                str(decision.composite_mews))
    col5.metric("🔢 Readings",
                str(st.session_state.reading_count))

    # ── Alert banner ────────────────────────────────────────────────────
    if decision.patient_alert:
        colour = LEVEL_COLOURS[decision.escalation_level]
        st.markdown(
            f"""<div style="background:{colour};padding:12px;border-radius:8px;
                color:white;font-size:16px;font-weight:bold;">
            🚨 ALERT — Level {decision.escalation_level}:
            {LEVEL_LABELS[decision.escalation_level]} |
            {decision.recommendation[:100]}
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown("")
    else:
        st.success(f"✅ Patient stable — {LEVEL_LABELS[0]}")

    # ── Main content ────────────────────────────────────────────────────
    left, right = st.columns([3, 1])

    with left:
        st.subheader("📈 Live Vital Signs")
        st.plotly_chart(build_vitals_chart(), use_container_width=True,
                        key=f"vitals_{st.session_state.reading_count}")

    with right:
        st.subheader("🎯 Escalation")
        st.plotly_chart(build_gauge(decision.escalation_level),
                        use_container_width=True,
                        key=f"gauge_{st.session_state.reading_count}")

        st.markdown(f"**Triggered rule:**")
        st.caption(decision.triggered_rule)
        st.markdown(f"**Agent confidence:** {decision.cooperative_score:.1%}")

        # Per-vital MEWS badges
        st.markdown("**Per-Vital MEWS**")
        pv = decision.per_vital
        for vital_key, label in [
            ("heart_rate",       "HR"),
            ("respiration_rate", "RR"),
            ("temperature_c",    "Temp"),
        ]:
            if vital_key in pv:
                r = pv[vital_key]
                badge_col = LEVEL_COLOURS.get(r["action"], "#999")
                st.markdown(
                    f'<span style="background:{badge_col};color:white;'
                    f'padding:2px 8px;border-radius:4px;font-size:13px;">'
                    f'{label} MEWS-{r["mews_score"]}</span>',
                    unsafe_allow_html=True,
                )

    # ── Alert history ───────────────────────────────────────────────────
    if st.session_state.alerts:
        st.subheader("🔔 Alert History")
        import pandas as pd
        df = pd.DataFrame(list(reversed(st.session_state.alerts[-20:])))
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Auto-refresh ────────────────────────────────────────────────────
    time.sleep(refresh_interval / 1000.0)
    st.rerun()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model_dir", default="output/models")
    parser.add_argument("--csv",       default=None)
    parser.add_argument("--device",    default="cpu")
    parser.add_argument("--api",       default=None,
                        help="Use API backend instead of direct inference")
    args, _ = parser.parse_known_args()

    if not _ST_OK:
        print("Install: pip install streamlit plotly")
        sys.exit(1)

    main_dashboard(
        model_dir = args.model_dir,
        csv_path  = args.csv,
        device    = args.device,
    )


if __name__ == "__main__":
    main()
