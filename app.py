import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="AtmosIQ ", page_icon="AQ", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --bg1: #f4efe6;
        --bg2: #e2efe7;
        --bg3: #f6f8ef;
        --card: rgba(255, 255, 255, 0.90);
        --title: #162a3f;
        --text: #1e2f2a;
        --muted: #566573;
        --accent: #006b5a;
        --accent2: #c58a2e;
        --good: #1f7a3c;
        --warn: #9b6c11;
        --bad: #b53333;
    }
    .stApp {
        background:
            radial-gradient(circle at 10% 12%, rgba(0,107,90,0.16), transparent 31%),
            radial-gradient(circle at 92% 10%, rgba(197,138,46,0.13), transparent 29%),
            linear-gradient(135deg, var(--bg1) 0%, var(--bg2) 46%, var(--bg3) 100%);
        color: var(--text);
    }
    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, #132033 0%, #1d3553 58%, #234a57 100%);
        border-right: 1px solid rgba(255,255,255,0.15);
    }
    [data-testid="stSidebar"] * {
        color: #eef5ff !important;
    }
    .main-title {
        color: var(--title);
        font-weight: 800;
        font-size: 2.2rem;
        letter-spacing: 0.4px;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-bottom: 1rem;
    }
    .card {
        background: var(--card);
        backdrop-filter: blur(7px);
        border: 1px solid rgba(255,255,255,0.65);
        padding: 1rem 1.05rem;
        border-radius: 18px;
        box-shadow: 0 10px 28px rgba(22,42,63,0.16);
    }
    .story-card {
        background: linear-gradient(165deg, #ffffff, #f6fbf8);
        border-left: 5px solid var(--accent2);
        border-radius: 13px;
        padding: 0.95rem 1rem;
        margin-bottom: 0.7rem;
        color: #223746;
        box-shadow: 0 8px 20px rgba(24,45,64,0.08);
    }
    .story-chip {
        display: inline-block;
        background: #e7f4ef;
        color: #214c3f;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.2rem 0.55rem;
        margin-right: 0.3rem;
        margin-bottom: 0.35rem;
    }
    .stButton>button {
        background: linear-gradient(95deg, var(--accent), #0f8d77);
        color: white;
        border: none;
        border-radius: 11px;
        font-weight: 700;
    }
    .badge {
        display: inline-block;
        background: rgba(255,255,255,0.94);
        color: #1f3b50;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.3rem 0.65rem;
        margin-bottom: 0.4rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--title) !important;
        font-weight: 800;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
    }
    .insight-card {
        background: #ffffff;
        border: 1px solid #dbe8de;
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        color: #243746;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


def parse_month(df: pd.DataFrame) -> pd.Series:
    if "Month" in df.columns:
        return pd.to_numeric(df["Month"], errors="coerce")
    for col in ["Datetime", "Date", "date", "datetime"]:
        if col in df.columns:
            dt = pd.to_datetime(df[col], errors="coerce")
            if dt.notna().any():
                return dt.dt.month
    return pd.Series([np.nan] * len(df), index=df.index)


def month_to_season(m: float) -> str:
    if pd.isna(m):
        return "Unknown"
    m = int(m)
    if m in [12, 1, 2]:
        return "Winter"
    if m in [3, 4, 5]:
        return "Summer"
    if m in [6, 7, 8, 9]:
        return "Monsoon"
    return "Post-Monsoon"


def monthly_delta_text(df: pd.DataFrame, value_col: str) -> str | None:
    if "_dt" not in df.columns or value_col not in df.columns:
        return None
    d = df.dropna(subset=["_dt", value_col]).copy()
    if d.empty:
        return None
    d["period"] = d["_dt"].dt.to_period("M")
    monthly = d.groupby("period")[value_col].mean().sort_index()
    if len(monthly) < 2:
        return None
    delta = float(monthly.iloc[-1] - monthly.iloc[-2])
    return f"{delta:+.2f} vs prev month"


def build_model_input(model_obj, temp: float, humidity: float, wind: float, month: int) -> pd.DataFrame:
    raw_map = {
        "temperature": temp,
        "temp": temp,
        "humidity": humidity,
        "windspeed": wind,
        "wind_speed": wind,
        "wind": wind,
        "month": month,
    }
    model_features = getattr(model_obj, "feature_names_in_", None)
    if model_features is None:
        model_features = ["Temperature", "Humidity", "WindSpeed", "Month"]

    payload = {}
    for feat in model_features:
        key = feat.lower().replace(" ", "").replace(".", "")
        payload[feat] = raw_map.get(key, 0.0)
    return pd.DataFrame([payload], columns=model_features)


def compute_wellness_score(aqi: float, pm25: float, temp: float, humidity: float, wind: float) -> float:
    aqi_component = np.clip(1 - (aqi / 500.0), 0, 1)
    pm25_component = np.clip(1 - (pm25 / 300.0), 0, 1)
    temp_component = np.clip(1 - (abs(temp - 24) / 20.0), 0, 1)
    humidity_component = np.clip(1 - (abs(humidity - 50) / 50.0), 0, 1)
    wind_component = np.clip(wind / 12.0, 0, 1)
    score = 100 * (
        0.42 * aqi_component
        + 0.28 * pm25_component
        + 0.10 * temp_component
        + 0.08 * humidity_component
        + 0.12 * wind_component
    )
    return float(np.clip(score, 0, 100))


def wellness_band(score: float) -> str:
    if score >= 75:
        return "Excellent"
    if score >= 60:
        return "Good"
    if score >= 45:
        return "Moderate"
    if score >= 30:
        return "Poor"
    return "Critical"


def humanize_item_token(token: str) -> str:
    t = token.replace("=", " is ").replace("_", " ").strip()
    return " ".join(word.capitalize() for word in t.split())


def recommendation_from_text(text: str) -> str:
    low = text.lower()
    actions = []
    if "high pm" in low or "pm2.5" in low or "pm10" in low:
        actions.append("reduce outdoor exertion and use N95 mask")
    if "low wind" in low:
        actions.append("avoid roadside zones during peak traffic")
    if "high humidity" in low:
        actions.append("prioritize indoor ventilation and dehumidification")
    if "hot" in low:
        actions.append("shift outdoor work to early morning")
    if "winter" in low:
        actions.append("issue morning advisory for vulnerable groups")
    if not actions:
        actions.append("monitor AQI every 3-4 hours and share local alerts")
    return "; ".join(actions[:2]).capitalize() + "."


def simulate_action_impact(base_aqi: float, base_pm25: float, traffic_cut: float, dust_control: float, green_cover: float, alert_compliance: float) -> dict:
    reduction_pct = (
        0.55 * traffic_cut
        + 0.60 * dust_control
        + 0.35 * green_cover
        + 0.28 * alert_compliance
    )
    reduction_pct = float(np.clip(reduction_pct, 0, 55))
    projected_aqi = max(20.0, base_aqi * (1 - reduction_pct / 100.0))
    projected_pm25 = max(8.0, base_pm25 * (1 - (reduction_pct * 1.05) / 100.0))
    exposure_hours_saved = float(np.clip(0.9 * reduction_pct, 0, 48))
    return {
        "reduction_pct": reduction_pct,
        "projected_aqi": projected_aqi,
        "projected_pm25": projected_pm25,
        "exposure_hours_saved": exposure_hours_saved,
    }


data = load_data("delhi_clustered.csv")
model = load_model("pollution_model.pkl")

data = data.copy()
data["Month"] = parse_month(data)
data["Season"] = data["Month"].apply(month_to_season)

cluster_features = [c for c in ["PM2.5", "PM10", "Temperature", "Humidity", "WindSpeed"] if c in data.columns]

if "Datetime" in data.columns:
    data["_dt"] = pd.to_datetime(data["Datetime"], errors="coerce")
elif "Date" in data.columns:
    data["_dt"] = pd.to_datetime(data["Date"], errors="coerce")
else:
    data["_dt"] = pd.NaT

st.sidebar.markdown("## AtmosIQ")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Clustering Insights", "Association Rules", "Prediction System", "Action Studio"],
)

cluster_options = sorted(data["Cluster"].dropna().unique().tolist()) if "Cluster" in data.columns else []
selected_clusters = st.sidebar.multiselect(
    "Cluster Filter",
    options=cluster_options,
    default=cluster_options,
)

filtered = data.copy()
if selected_clusters and "Cluster" in filtered.columns:
    filtered = filtered[filtered["Cluster"].isin(selected_clusters)]

season_options = sorted(filtered["Season"].dropna().unique().tolist()) if "Season" in filtered.columns else []
selected_seasons = st.sidebar.multiselect("Season Filter", options=season_options, default=season_options)
if selected_seasons and "Season" in filtered.columns:
    filtered = filtered[filtered["Season"].isin(selected_seasons)]

if filtered["_dt"].notna().any():
    min_date = filtered["_dt"].min().date()
    max_date = filtered["_dt"].max().date()
    date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered = filtered[(filtered["_dt"].isna()) | ((filtered["_dt"] >= start_dt) & (filtered["_dt"] <= end_dt))]

st.markdown('<div class="main-title">AtmosIQ</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Interactive environmental intelligence for air quality, weather, and risk patterns</div>',
    unsafe_allow_html=True,
)
st.markdown(f'<div class="badge">Records in view: {len(filtered):,}</div>', unsafe_allow_html=True)

st.sidebar.markdown("### Export")
filtered_csv = filtered.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="Download Filtered Data (CSV)",
    data=filtered_csv,
    file_name="atmosiq_filtered_data.csv",
    mime="text/csv",
    use_container_width=True,
)

if filtered.empty:
    st.warning("No data available for current filters. Adjust sidebar filters to continue.")
    st.stop()

if page == "Overview":
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)

    avg_aqi = filtered["AQI"].mean() if "AQI" in filtered.columns else np.nan
    avg_pm25 = filtered["PM2.5"].mean() if "PM2.5" in filtered.columns else np.nan
    avg_temp = filtered["Temperature"].mean() if "Temperature" in filtered.columns else np.nan
    avg_humidity = filtered["Humidity"].mean() if "Humidity" in filtered.columns else np.nan
    avg_wind = filtered["WindSpeed"].mean() if "WindSpeed" in filtered.columns else np.nan
    wellness = compute_wellness_score(
        aqi=avg_aqi if not np.isnan(avg_aqi) else 180.0,
        pm25=avg_pm25 if not np.isnan(avg_pm25) else 120.0,
        temp=avg_temp if not np.isnan(avg_temp) else 28.0,
        humidity=avg_humidity if not np.isnan(avg_humidity) else 55.0,
        wind=avg_wind if not np.isnan(avg_wind) else 4.0,
    )
    high_days = (
        int((filtered["AQI"] >= 300).sum())
        if "AQI" in filtered.columns and filtered["AQI"].notna().any()
        else 0
    )

    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Average AQI", f"{avg_aqi:.1f}" if not np.isnan(avg_aqi) else "N/A", delta=monthly_delta_text(filtered, "AQI"))
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Average PM2.5", f"{avg_pm25:.1f}" if not np.isnan(avg_pm25) else "N/A", delta=monthly_delta_text(filtered, "PM2.5"))
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Average Temp (C)", f"{avg_temp:.1f}" if not np.isnan(avg_temp) else "N/A", delta=monthly_delta_text(filtered, "Temperature"))
        st.markdown("</div>", unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Severe AQI Days", str(high_days))
        st.markdown("</div>", unsafe_allow_html=True)
    with c5:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Avg Humidity (%)", f"{avg_humidity:.1f}" if not np.isnan(avg_humidity) else "N/A", delta=monthly_delta_text(filtered, "Humidity"))
        st.markdown("</div>", unsafe_allow_html=True)
    with c6:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Avg Wind Speed", f"{avg_wind:.1f}" if not np.isnan(avg_wind) else "N/A", delta=monthly_delta_text(filtered, "WindSpeed"))
        st.markdown("</div>", unsafe_allow_html=True)
    with c7:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Live Wellness Score", f"{wellness:.1f}", delta=wellness_band(wellness))
        st.markdown("</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Trend", "Distributions", "Data"])

    with tab1:
        a, b = st.columns((1.2, 1))
        with a:
            st.markdown("### AQI Trend")
            if filtered["_dt"].notna().any() and "AQI" in filtered.columns:
                trend = filtered.dropna(subset=["_dt", "AQI"]).sort_values("_dt")
                trend = trend.set_index("_dt")["AQI"].resample("M").mean()
                st.line_chart(trend, use_container_width=True)
            else:
                st.info("No datetime or AQI data available for trend chart.")

        with b:
            st.markdown("### AQI Bucket Mix")
            if "AQI_Bucket" in filtered.columns and filtered["AQI_Bucket"].notna().any():
                pie = filtered["AQI_Bucket"].value_counts()
                fig, ax = plt.subplots(figsize=(5.2, 4.2))
                ax.pie(pie.values, labels=pie.index, autopct="%1.1f%%", startangle=120)
                ax.axis("equal")
                st.pyplot(fig, use_container_width=True)
            else:
                st.info("AQI_Bucket column not available.")

    with tab2:
        x, y = st.columns(2)
        with x:
            st.markdown("### Seasonal Distribution")
            season_counts = filtered["Season"].value_counts(dropna=False)
            st.bar_chart(season_counts, use_container_width=True)
        with y:
            st.markdown("### Pollutant Selector")
            poll_col = st.selectbox("Choose pollutant", options=[c for c in ["PM2.5", "PM10", "NO2", "SO2", "O3"] if c in filtered.columns])
            if poll_col and filtered["_dt"].notna().any():
                p = filtered.dropna(subset=["_dt", poll_col]).sort_values("_dt").set_index("_dt")[poll_col].resample("M").mean()
                st.area_chart(p, use_container_width=True)
            elif poll_col:
                st.info("Datetime not available for time trend.")

    with tab3:
        st.markdown("### Sample Data")
        st.dataframe(filtered.head(500), use_container_width=True)

    st.markdown("### Smart Insights")
    i1, i2, i3 = st.columns(3)

    top_month_text = "N/A"
    if filtered["_dt"].notna().any() and "AQI" in filtered.columns:
        monthly = filtered.dropna(subset=["_dt", "AQI"]).copy()
        if not monthly.empty:
            monthly["month_name"] = monthly["_dt"].dt.month_name()
            m = monthly.groupby("month_name")["AQI"].mean().sort_values(ascending=False)
            if not m.empty:
                top_month_text = f"{m.index[0]} ({m.iloc[0]:.1f})"

    corr_text = "N/A"
    if "AQI" in filtered.columns and "WindSpeed" in filtered.columns:
        corr_df = filtered[["AQI", "WindSpeed"]].dropna()
        if len(corr_df) > 2:
            corr = corr_df["AQI"].corr(corr_df["WindSpeed"])
            if pd.notna(corr):
                relation = "inverse" if corr < 0 else "direct"
                corr_text = f"{corr:.2f} ({relation})"

    risky_cluster = "N/A"
    if "Cluster" in filtered.columns and "AQI" in filtered.columns:
        c = filtered.dropna(subset=["Cluster", "AQI"]).groupby("Cluster")["AQI"].mean().sort_values(ascending=False)
        if not c.empty:
            risky_cluster = f"Cluster {c.index[0]} ({c.iloc[0]:.1f} AQI)"

    with i1:
        st.markdown(
            f'<div class="insight-card"><b>Highest Pollution Month</b><br>{top_month_text}</div>',
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            f'<div class="insight-card"><b>AQI vs Wind Correlation</b><br>{corr_text}</div>',
            unsafe_allow_html=True,
        )
    with i3:
        st.markdown(
            f'<div class="insight-card"><b>Highest Risk Cluster</b><br>{risky_cluster}</div>',
            unsafe_allow_html=True,
        )

elif page == "Clustering Insights":
    st.markdown("### Cluster Characteristics")
    if "Cluster" not in filtered.columns or not cluster_features:
        st.warning("Required clustering columns are missing.")
    else:
        summary = filtered.groupby("Cluster")[cluster_features].mean().round(2)
        st.dataframe(summary, use_container_width=True)

        st.markdown("### PCA Cluster Map")
        pca_df = filtered.dropna(subset=cluster_features + ["Cluster"]).copy()
        if len(pca_df) < 5:
            st.info("Not enough rows for PCA after filtering.")
        else:
            X = pca_df[cluster_features]
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            pca = PCA(n_components=2)
            comps = pca.fit_transform(X_scaled)
            pca_plot = pd.DataFrame(
                {"PC1": comps[:, 0], "PC2": comps[:, 1], "Cluster": pca_df["Cluster"].astype(str)}
            )

            fig, ax = plt.subplots(figsize=(10, 5))
            for g in sorted(pca_plot["Cluster"].unique()):
                d = pca_plot[pca_plot["Cluster"] == g]
                ax.scatter(d["PC1"], d["PC2"], s=22, alpha=0.75, label=f"Cluster {g}")
            ax.set_xlabel("Principal Component 1")
            ax.set_ylabel("Principal Component 2")
            ax.legend()
            ax.grid(alpha=0.25)
            st.pyplot(fig, use_container_width=True)

elif page == "Association Rules":
    st.markdown("### Public Insight Engine")
    st.caption("Pattern mining translated into simple signals and practical recommendations.")
    req = ["PM2.5", "WindSpeed", "Humidity", "Temperature", "Season"]
    missing = [c for c in req if c not in filtered.columns]
    if missing:
        st.error(f"Cannot run association mining. Missing columns: {', '.join(missing)}")
    else:
        d = filtered.copy()
        d["PM_Category"] = pd.cut(
            d["PM2.5"],
            bins=[-np.inf, 100, 200, np.inf],
            labels=["Low_PM", "Moderate_PM", "High_PM"],
            include_lowest=True,
        )
        d["Wind_Category"] = pd.cut(
            d["WindSpeed"],
            bins=[-np.inf, 3, 7, np.inf],
            labels=["Low_Wind", "Medium_Wind", "High_Wind"],
            include_lowest=True,
        )
        d["Humidity_Category"] = pd.cut(
            d["Humidity"],
            bins=[-np.inf, 40, 70, np.inf],
            labels=["Low_Humidity", "Medium_Humidity", "High_Humidity"],
            include_lowest=True,
        )
        d["Temp_Category"] = pd.cut(
            d["Temperature"],
            bins=[-np.inf, 20, 35, np.inf],
            labels=["Cold", "Moderate_Temp", "Hot"],
            include_lowest=True,
        )
        basket = pd.get_dummies(
            d[["PM_Category", "Wind_Category", "Humidity_Category", "Temp_Category", "Season"]].astype(str),
            prefix_sep="=",
        )

        if basket.empty:
            st.info("No transaction data available after preprocessing.")
        else:
            min_support = st.slider("Pattern Coverage", 0.02, 0.25, 0.08, 0.01)
            min_conf = st.slider("Pattern Reliability", 0.30, 0.95, 0.60, 0.05)
            top_n = st.slider("No. of Insights", 3, 12, 6)

            freq = apriori(basket, min_support=min_support, use_colnames=True)
            if freq.empty:
                st.warning("No stable patterns found for this filter. Try lower coverage.")
            else:
                rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
                
                # Pruning: Remove redundant rules with lift <= 1
                rules = rules[rules["lift"] > 1.0].sort_values(["lift", "confidence"], ascending=False)
                
                # Additional pruning: Calculate and filter by conviction (strength of implication)
                rules["conviction"] = (1 - rules["consequent support"]) / (1 - rules["confidence"] + 1e-10)
                rules = rules[rules["conviction"] > 1.1]
                
                if rules.empty:
                    st.warning("No reliable behavior pattern found after pruning. Try lowering reliability or coverage.")
                else:
                    show = rules.head(top_n)
                    st.markdown("#### What Usually Happens")
                    for _, row in show.iterrows():
                        ant = ", ".join([humanize_item_token(str(x)) for x in sorted(list(row["antecedents"]))])
                        con = ", ".join([humanize_item_token(str(x)) for x in sorted(list(row["consequents"]))])
                        impact_level = "High Signal" if row["lift"] >= 1.8 else "Medium Signal"
                        rec = recommendation_from_text(f"{ant} {con}")
                        st.markdown(
                            f"""
                            <div class="story-card">
                                <div class="story-chip">{impact_level}</div>
                                <b>Observed Pattern:</b> When <i>{ant}</i>, we frequently observe <i>{con}</i>.<br/>
                                <b>Confidence:</b> {row['confidence']*100:.1f}% |
                                <b>Pattern Strength:</b> {row['lift']:.2f}x<br/>
                                <b>Action:</b> {rec}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.download_button(
                        label="Download Insight Table (CSV)",
                        data=show.to_csv(index=False).encode("utf-8"),
                        file_name="atmosiq_public_insights.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

elif page == "Prediction System":
    st.markdown("### Pollution Risk Simulator")
    c1, c2 = st.columns(2)
    with c1:
        temp = st.slider("Temperature (C)", min_value=-5, max_value=55, value=28)
        humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=55)
    with c2:
        wind = st.slider("Wind Speed", min_value=0, max_value=25, value=5)
        month = st.selectbox("Month", options=list(range(1, 13)), index=2)

    if st.button("Analyze Environment", type="primary", use_container_width=True):
        sample = build_model_input(model, temp=temp, humidity=humidity, wind=wind, month=month)
        pred = model.predict(sample)[0]
        probs = model.predict_proba(sample)[0] if hasattr(model, "predict_proba") else None

        severity = str(pred).lower()
        if "high" in severity:
            st.error(f"Predicted Risk: {pred}")
        elif "moderate" in severity or "medium" in severity:
            st.warning(f"Predicted Risk: {pred}")
        else:
            st.success(f"Predicted Risk: {pred}")

        if probs is not None:
            classes = [str(c) for c in getattr(model, "classes_", [f"Class {i}" for i in range(len(probs))])]
            prob_df = pd.DataFrame({"Class": classes, "Probability (%)": np.round(probs * 100, 2)})
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            st.bar_chart(prob_df.set_index("Class"), use_container_width=True)

        season_label = month_to_season(month)
        st.info(f"Insight: Month {month} falls in {season_label}. Increasing wind speed usually helps pollutant dispersion.")

elif page == "Action Studio":
    st.markdown("### Action Studio")
    st.caption("A practical planner that translates your actions into projected AQI and exposure improvement.")

    c1, c2 = st.columns(2)
    with c1:
        base_aqi = st.slider("Current AQI", 40, 500, 220)
        base_pm25 = st.slider("Current PM2.5", 10, 500, 155)
    with c2:
        traffic_cut = st.slider("Traffic Emission Control (%)", 0, 40, 12) / 100.0
        dust_control = st.slider("Construction Dust Control (%)", 0, 40, 14) / 100.0
        green_cover = st.slider("Short-Term Green Barrier (%)", 0, 30, 8) / 100.0
        alert_compliance = st.slider("Citizen Alert Compliance (%)", 0, 40, 20) / 100.0

    projected = simulate_action_impact(
        base_aqi=float(base_aqi),
        base_pm25=float(base_pm25),
        traffic_cut=float(traffic_cut * 100),
        dust_control=float(dust_control * 100),
        green_cover=float(green_cover * 100),
        alert_compliance=float(alert_compliance * 100),
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Projected AQI", f"{projected['projected_aqi']:.1f}", f"{projected['projected_aqi'] - base_aqi:+.1f}")
    with d2:
        st.metric("Projected PM2.5", f"{projected['projected_pm25']:.1f}", f"{projected['projected_pm25'] - base_pm25:+.1f}")
    with d3:
        st.metric("Expected Improvement", f"{projected['reduction_pct']:.1f}%")
    with d4:
        st.metric("Exposure Hours Saved", f"{projected['exposure_hours_saved']:.1f} hrs/week")

    rank = pd.DataFrame(
        [
            {"Action": "Traffic Emission Control", "Weight": traffic_cut * 0.55},
            {"Action": "Construction Dust Control", "Weight": dust_control * 0.60},
            {"Action": "Green Barrier Expansion", "Weight": green_cover * 0.35},
            {"Action": "Citizen Alert Compliance", "Weight": alert_compliance * 0.28},
        ]
    ).sort_values("Weight", ascending=False)
    rank["Impact Score"] = (rank["Weight"] * 100).round(1)

    st.markdown("#### Priority Action Order")
    st.dataframe(rank[["Action", "Impact Score"]], use_container_width=True, hide_index=True)

    top_action = rank.iloc[0]["Action"]
    st.markdown(
        f"""
        <div class="story-card">
            <div class="story-chip">Operational Brief</div>
            If resources are limited, start with <b>{top_action}</b>. 
            This plan estimates <b>{projected['reduction_pct']:.1f}% cleaner air conditions</b> and around 
            <b>{projected['exposure_hours_saved']:.1f} healthier outdoor hours/week</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.caption("AtmosIQ  | Robust, interactive, and error-safe environmental analytics")
