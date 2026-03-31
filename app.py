import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")
from url_detector import load_url_model, score_url, URL_FEATURES

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield · Transaction Fraud Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  .kpi {
    background: var(--background-color);
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 14px; padding: 18px 22px; text-align: center;
  }
  .kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing:.08em; color:#888; margin-bottom:6px; }
  .kpi-value { font-size: 28px; font-weight: 700; }
  .kpi-sub   { font-size: 12px; color:#888; margin-top:3px; }
  .green  { color: #16a34a; }
  .red    { color: #dc2626; }
  .blue   { color: #2563eb; }
  .amber  { color: #d97706; }
  .purple { color: #7c3aed; }

  .section {
    font-size: 12px; font-weight: 600; text-transform: uppercase;
    letter-spacing:.1em; color:#888;
    border-bottom: 1px solid rgba(128,128,128,0.2);
    padding-bottom:6px; margin:24px 0 14px;
  }
  .insight {
    background: rgba(99,102,241,0.08); border-left: 3px solid #6366f1;
    border-radius: 0 8px 8px 0; padding:10px 14px;
    font-size:13px; margin:5px 0; line-height:1.6;
  }
  .alert-fraud {
    background: rgba(220,38,38,0.08); border: 1px solid #dc2626;
    border-radius: 14px; padding: 24px; text-align: center; margin:1rem 0;
  }
  .alert-normal {
    background: rgba(22,163,74,0.08); border: 1px solid #16a34a;
    border-radius: 14px; padding: 24px; text-align: center; margin:1rem 0;
  }
  .alert-title { font-size: 22px; font-weight: 700; margin: 8px 0; }
  .alert-prob  { font-size: 38px; font-weight: 700; }

  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Load everything ───────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("xgb_model.pkl",  "rb") as f: xgb_model  = pickle.load(f)
    with open("iso_model.pkl",  "rb") as f: iso_model  = pickle.load(f)
    with open("scaler.pkl",     "rb") as f: scaler     = pickle.load(f)
    with open("le_merchant.pkl","rb") as f: le         = pickle.load(f)
    return xgb_model, iso_model, scaler, le

@st.cache_data
def load_metrics():
    with open("metrics.json") as f: return json.load(f)

@st.cache_data
def load_demo():
    return pd.read_csv("predictions_demo.csv")

@st.cache_data
def load_txns():
    return pd.read_csv("transactions.csv")

xgb_model, iso_model, scaler, le = load_models()

@st.cache_resource
def load_url():
    return load_url_model()
url_model = load_url()
metrics  = load_metrics()
demo_df  = load_demo()
txns_df  = load_txns()

FEATURES = metrics["features"]

def predict_transaction(row_dict):
    """Score a single transaction."""
    row = pd.DataFrame([row_dict])
    row["amount_log"]        = np.log1p(row["amount"])
    row["high_amount"]       = (row["amount"] > 500).astype(int)
    row["very_high_amount"]  = (row["amount"] > 1500).astype(int)
    row["high_velocity"]     = (row["velocity_1h"] >= 3).astype(int)
    row["risky_combo"]       = (
        (row["is_night"] == 1) &
        (row["location_mismatch"] == 1) &
        (row["card_present"] == 0)
    ).astype(int)
    row["weekend_night"]     = (row["is_night"] & row["is_weekend"]).astype(int)
    row["abs_deviation"]     = row["amount_deviation"].abs()
    row["merchant_cat_enc"]  = le.transform([row["merchant_category"].iloc[0]])[0]

    base_features = [f for f in FEATURES if f != "iso_score"]
    row_scaled = scaler.transform(row[base_features])
    iso_score  = -iso_model.score_samples(row_scaled)
    iso_norm   = (iso_score - metrics["iso_min"]) / (metrics["iso_max"] - metrics["iso_min"])
    iso_norm   = float(np.clip(float(iso_norm[0]), 0, 1))
    row["iso_score"] = iso_norm

    prob = xgb_model.predict_proba(row[FEATURES])[0][1]
    return float(prob), float(iso_norm)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ FraudShield")
    st.markdown("<div style='color:#888;font-size:12px;margin-bottom:1rem'>Transaction Fraud Detection System</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**🧠 Model Performance**")
    st.markdown(f"ROC-AUC:   **{metrics['auc_roc']}**")
    st.markdown(f"PR-AUC:    **{metrics['auc_pr']}**")
    st.markdown(f"F1 Score:  **{metrics['f1']}**")
    st.markdown(f"Precision: **{metrics['precision']}**")
    st.markdown(f"Recall:    **{metrics['recall']}**")
    st.markdown("---")
    st.markdown(f"<div style='color:#888;font-size:11px'>Dataset: {metrics['total_txns']:,} transactions<br>Fraud rate: {metrics['fraud_rate']}%<br>Algorithm: XGBoost + Isolation Forest<br>Imbalance fix: SMOTE</div>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🛡️ FraudShield — Transaction Fraud Detection")
st.markdown("<div style='color:#888;font-size:13px;margin-bottom:1.5rem'>Real-time fraud scoring powered by XGBoost + Isolation Forest ensemble</div>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🔍 Score Transaction", "📁 Batch Analysis", "🧠 Model Insights", "🔗 URL Phishing Detector"])

# ════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ════════════════════════════════════════════════════════════
with tab1:
    fraud_df  = txns_df[txns_df["is_fraud"] == 1]
    normal_df = txns_df[txns_df["is_fraud"] == 0]
    fraud_rate   = txns_df["is_fraud"].mean() * 100
    fraud_amount = fraud_df["amount"].sum()
    avg_fraud_amt= fraud_df["amount"].mean()
    total_amount = txns_df["amount"].sum()

    # KPIs
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Total Transactions</div><div class="kpi-value blue">{len(txns_df):,}</div><div class="kpi-sub">Analysed</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Fraud Rate</div><div class="kpi-value red">{fraud_rate:.2f}%</div><div class="kpi-sub">{len(fraud_df):,} fraudulent</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Total Fraud Amount</div><div class="kpi-value red">${fraud_amount:,.0f}</div><div class="kpi-sub">Avg ${avg_fraud_amt:.0f} per fraud</div></div>', unsafe_allow_html=True)
    with c4:
        fraud_pct_amount = fraud_amount / total_amount * 100
        st.markdown(f'<div class="kpi"><div class="kpi-label">Revenue at Risk</div><div class="kpi-value amber">{fraud_pct_amount:.1f}%</div><div class="kpi-sub">Of total transaction volume</div></div>', unsafe_allow_html=True)

    st.markdown("<div class='section'>Fraud Patterns</div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        # Fraud by merchant category
        cat_fraud = txns_df.groupby("merchant_category").agg(
            fraud=("is_fraud","sum"),
            total=("is_fraud","count")
        ).reset_index()
        cat_fraud["fraud_rate"] = (cat_fraud["fraud"] / cat_fraud["total"] * 100).round(2)
        cat_fraud = cat_fraud.sort_values("fraud_rate", ascending=True)

        fig_cat = px.bar(cat_fraud, x="fraud_rate", y="merchant_category",
            orientation="h", color="fraud_rate",
            color_continuous_scale=["#bbf7d0","#fbbf24","#dc2626"],
            text=cat_fraud["fraud_rate"].apply(lambda x: f"{x:.1f}%"))
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            coloraxis_showscale=False, showlegend=False,
            xaxis=dict(showgrid=False, visible=False, title="Fraud Rate %"),
            yaxis=dict(showgrid=False),
            margin=dict(l=10,r=70,t=10,b=10))
        st.markdown("**Fraud Rate by Merchant Category**")
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_r:
        # Fraud by hour
        hour_fraud = txns_df.groupby("hour").agg(
            fraud_rate=("is_fraud","mean")
        ).reset_index()
        hour_fraud["fraud_rate"] *= 100

        fig_hour = go.Figure(go.Bar(
            x=hour_fraud["hour"], y=hour_fraud["fraud_rate"],
            marker_color=[
                "#dc2626" if (h >= 23 or h <= 5) else
                "#d97706" if (h >= 22 or h <= 6) else "#16a34a"
                for h in hour_fraud["hour"]
            ],
            text=hour_fraud["fraud_rate"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside", textfont_size=9,
        ))
        fig_hour.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            xaxis=dict(title="Hour of Day", showgrid=False,
                       tickvals=list(range(0,24,2))),
            yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)",
                       title="Fraud Rate %", visible=False),
            margin=dict(l=10,r=10,t=10,b=10))
        st.markdown("**Fraud Rate by Hour (red = night hours)**")
        st.plotly_chart(fig_hour, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        # Amount distribution
        fig_amt = go.Figure()
        fig_amt.add_trace(go.Histogram(
            x=fraud_df["amount"].clip(upper=2000), name="Fraud",
            marker_color="#dc2626", opacity=0.7, nbinsx=40))
        fig_amt.add_trace(go.Histogram(
            x=normal_df["amount"].clip(upper=2000).sample(2000), name="Normal",
            marker_color="#16a34a", opacity=0.5, nbinsx=40))
        fig_amt.update_layout(height=260, barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11), legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(title="Amount ($)", showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
            margin=dict(l=10,r=10,t=30,b=10))
        st.markdown("**Transaction Amount Distribution**")
        st.plotly_chart(fig_amt, use_container_width=True)

    with col_b:
        # Risk factors
        risk_data = {
            "Factor":     ["Night transaction","Location mismatch","Card not present","High velocity (3+/hr)","Amount > $500"],
            "Fraud Rate": [
                txns_df[txns_df["is_night"]==1]["is_fraud"].mean()*100,
                txns_df[txns_df["location_mismatch"]==1]["is_fraud"].mean()*100,
                txns_df[txns_df["card_present"]==0]["is_fraud"].mean()*100,
                txns_df[txns_df["velocity_1h"]>=3]["is_fraud"].mean()*100,
                txns_df[txns_df["amount"]>500]["is_fraud"].mean()*100,
            ]
        }
        rf_df = pd.DataFrame(risk_data).sort_values("Fraud Rate")
        fig_rf = px.bar(rf_df, x="Fraud Rate", y="Factor", orientation="h",
            color="Fraud Rate", color_continuous_scale=["#fbbf24","#dc2626"],
            text=rf_df["Fraud Rate"].apply(lambda x: f"{x:.1f}%"))
        fig_rf.update_traces(textposition="outside")
        fig_rf.update_layout(height=260, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            coloraxis_showscale=False,
            xaxis=dict(showgrid=False, visible=False),
            yaxis=dict(showgrid=False),
            margin=dict(l=10,r=60,t=10,b=10))
        st.markdown("**Risk Factor Analysis**")
        st.plotly_chart(fig_rf, use_container_width=True)

    # Insights
    st.markdown("<div class='section'>Key Findings</div>", unsafe_allow_html=True)
    top_cat     = txns_df.groupby("merchant_category")["is_fraud"].mean().idxmax()
    top_cat_rate= txns_df.groupby("merchant_category")["is_fraud"].mean().max()*100
    night_rate  = txns_df[txns_df["is_night"]==1]["is_fraud"].mean()*100
    loc_rate    = txns_df[txns_df["location_mismatch"]==1]["is_fraud"].mean()*100
    vel_rate    = txns_df[txns_df["velocity_1h"]>=3]["is_fraud"].mean()*100

    for ins in [
        f"🏪 <b>{top_cat.replace('_',' ').title()}</b> has the highest fraud rate at <b>{top_cat_rate:.1f}%</b> — flag these transactions for review.",
        f"🌙 Night transactions (11pm–5am) have a <b>{night_rate:.1f}%</b> fraud rate — {night_rate/fraud_rate:.1f}x higher than average.",
        f"📍 Location mismatch raises fraud risk to <b>{loc_rate:.1f}%</b> — implement real-time location verification.",
        f"⚡ High velocity (3+ transactions/hour) correlates with <b>{vel_rate:.1f}%</b> fraud rate — add rate limiting.",
        f"💰 Total fraud exposure: <b>${fraud_amount:,.0f}</b> across <b>{len(fraud_df):,}</b> transactions in this dataset.",
    ]:
        st.markdown(f'<div class="insight">{ins}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 2 — SCORE SINGLE TRANSACTION
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Score a single transaction in real-time")
    st.markdown("<div style='color:#888;font-size:13px;margin-bottom:1rem'>Fill in the transaction details and click Score — results in under 1 second.</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Transaction Details**")
        amount   = st.number_input("Amount ($)", min_value=1.0, max_value=10000.0, value=250.0, step=10.0)
        merchant = st.selectbox("Merchant Category",
            ["grocery","restaurant","online_retail","gas_station",
             "travel","electronics","atm","luxury","pharmacy","entertainment"])
        hour     = st.slider("Hour of Day", 0, 23, 14)
        dow      = st.selectbox("Day of Week", [0,1,2,3,4,5,6],
            format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])

    with col2:
        st.markdown("**Security Signals**")
        card_present     = st.selectbox("Card Present",           ["Yes","No"])
        location_mismatch= st.selectbox("Location Mismatch",      ["No","Yes"])
        velocity_1h      = st.slider("Transactions in last hour", 0, 10, 1)
        velocity_24h     = st.slider("Transactions in last 24h",  0, 50, 5)
        days_since_last  = st.slider("Days since last transaction",0.0, 30.0, 1.0, step=0.1)

    with col3:
        st.markdown("**Customer Profile**")
        customer_avg = st.number_input("Customer avg transaction ($)", 10.0, 1000.0, 75.0, step=5.0)
        amount_dev   = round((amount - customer_avg) / (customer_avg + 1), 3)
        st.metric("Amount deviation", f"{amount_dev:.2f}x", help="How much this differs from customer average")

        is_night   = 1 if (hour >= 23 or hour <= 5) else 0
        is_weekend = 1 if dow >= 5 else 0
        st.metric("Night transaction",   "🌙 Yes" if is_night   else "☀️ No")
        st.metric("Weekend transaction", "📅 Yes" if is_weekend else "📅 No")

    if st.button("🔍 Score This Transaction", type="primary", use_container_width=True):
        input_dict = {
            "amount":            amount,
            "hour":              hour,
            "day_of_week":       dow,
            "is_night":          is_night,
            "is_weekend":        is_weekend,
            "card_present":      1 if card_present == "Yes" else 0,
            "location_mismatch": 1 if location_mismatch == "Yes" else 0,
            "velocity_1h":       velocity_1h,
            "velocity_24h":      velocity_24h,
            "days_since_last":   days_since_last,
            "customer_avg_amount": customer_avg,
            "amount_deviation":  amount_dev,
            "merchant_category": merchant,
        }

        prob, iso_score = predict_transaction(input_dict)
        is_fraud_pred   = prob >= 0.5
        risk_label      = "🔴 HIGH RISK" if prob >= 0.6 else ("🟡 MEDIUM RISK" if prob >= 0.3 else "🟢 LOW RISK")

        st.markdown("---")
        col_res, col_gauge = st.columns([1, 1])

        with col_res:
            if is_fraud_pred:
                st.markdown(f"""
                <div class="alert-fraud">
                  <div style="font-size:52px">🚨</div>
                  <div class="alert-title" style="color:#dc2626">FRAUD DETECTED</div>
                  <div class="alert-prob" style="color:#dc2626">{prob*100:.1f}%</div>
                  <div style="font-size:13px;color:#888;margin-top:6px">Fraud probability · {risk_label}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-normal">
                  <div style="font-size:52px">✅</div>
                  <div class="alert-title" style="color:#16a34a">TRANSACTION NORMAL</div>
                  <div class="alert-prob" style="color:#16a34a">{prob*100:.1f}%</div>
                  <div style="font-size:13px;color:#888;margin-top:6px">Fraud probability · {risk_label}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown(f"**Anomaly score (Isolation Forest):** `{iso_score:.3f}`")
            st.progress(float(iso_score), text=f"Anomaly score: {iso_score:.3f}")

        with col_gauge:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number=dict(suffix="%", font=dict(size=32)),
                gauge=dict(
                    axis=dict(range=[0,100]),
                    bar=dict(color="#dc2626" if prob>=0.5 else "#16a34a", thickness=0.3),
                    steps=[
                        dict(range=[0,30],   color="rgba(22,163,74,0.12)"),
                        dict(range=[30,60],  color="rgba(217,119,6,0.12)"),
                        dict(range=[60,100], color="rgba(220,38,38,0.12)"),
                    ],
                    threshold=dict(line=dict(color="gray", width=2), value=50)
                ),
                title=dict(text="Fraud Probability", font=dict(size=14))
            ))
            fig_g.update_layout(height=250, paper_bgcolor="rgba(0,0,0,0)",
                font=dict(size=12), margin=dict(l=20,r=20,t=50,b=10))
            st.plotly_chart(fig_g, use_container_width=True)

        # Actions
        st.markdown("<div class='section'>Recommended Actions</div>", unsafe_allow_html=True)
        actions = []
        if prob >= 0.7:
            actions.append("🚫 <b>Block transaction immediately</b> and notify the customer via SMS/email.")
        elif prob >= 0.5:
            actions.append("⏸️ <b>Hold transaction for manual review</b> — request additional verification.")
        if location_mismatch == "Yes":
            actions.append("📍 <b>Verify customer location</b> — transaction originated from an unusual location.")
        if velocity_1h >= 3:
            actions.append(f"⚡ <b>Rate limit triggered</b> — {velocity_1h} transactions in the last hour. Temporarily freeze card.")
        if card_present == "No" and amount > 500:
            actions.append("💳 <b>Card-not-present + high amount</b> — request 3DS authentication or OTP.")
        if is_night and prob > 0.3:
            actions.append("🌙 <b>Late night transaction</b> — send real-time notification to cardholder to confirm.")
        if not actions:
            actions.append("✅ <b>Transaction looks normal.</b> Process as usual and monitor for pattern changes.")
        for a in actions:
            st.markdown(f'<div class="insight">{a}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 3 — BATCH ANALYSIS
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Batch fraud analysis on test transactions")

    high   = (demo_df["risk_level"] == "🔴 High").sum()
    medium = (demo_df["risk_level"] == "🟡 Medium").sum()
    low    = (demo_df["risk_level"] == "🟢 Low").sum()
    total_flagged = (demo_df["fraud_prediction"] == "🚨 FRAUD").sum()

    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Flagged Fraud</div><div class="kpi-value red">{total_flagged:,}</div><div class="kpi-sub">Of {len(demo_df):,} scored</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi"><div class="kpi-label">High Risk</div><div class="kpi-value red">{high:,}</div><div class="kpi-sub">Immediate action</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Medium Risk</div><div class="kpi-value amber">{medium:,}</div><div class="kpi-sub">Monitor closely</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Low Risk</div><div class="kpi-value green">{low:,}</div><div class="kpi-sub">Normal</div></div>', unsafe_allow_html=True)

    st.markdown("")
    risk_filter = st.selectbox("Filter by Risk", ["All","🔴 High","🟡 Medium","🟢 Low"])
    show_df = demo_df if risk_filter == "All" else demo_df[demo_df["risk_level"] == risk_filter]

    # Probability distribution
    fig_dist = px.histogram(demo_df, x="fraud_probability", nbins=40,
        color="risk_level",
        color_discrete_map={"🔴 High":"#dc2626","🟡 Medium":"#d97706","🟢 Low":"#16a34a"})
    fig_dist.add_vline(x=50, line_dash="dash", line_color="gray",
                       annotation_text="Decision threshold (50%)")
    fig_dist.update_layout(height=240, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
        legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Fraud Probability (%)", showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
        margin=dict(l=10,r=10,t=10,b=10), bargap=0.05)
    st.plotly_chart(fig_dist, use_container_width=True)

    cols = ["transaction_id","merchant_category","amount","hour",
            "fraud_probability","risk_level","fraud_prediction"]
    st.dataframe(
        show_df[cols].sort_values("fraud_probability", ascending=False).head(100),
        use_container_width=True, hide_index=True
    )
    csv = show_df[cols].to_csv(index=False)
    st.download_button("⬇️ Download Fraud Report CSV", csv, "fraud_report.csv", "text/csv")

# ════════════════════════════════════════════════════════════
# TAB 4 — MODEL INSIGHTS
# ════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Model explainability & performance")

    # Metrics KPIs
    c1,c2,c3,c4,c5 = st.columns(5)
    cards = [
        (c1, "ROC-AUC",   str(metrics["auc_roc"]), "blue"),
        (c2, "PR-AUC",    str(metrics["auc_pr"]),  "purple"),
        (c3, "F1 Score",  str(metrics["f1"]),      "green"),
        (c4, "Precision", str(metrics["precision"]),"amber"),
        (c5, "Recall",    str(metrics["recall"]),   "red"),
    ]
    for col, label, val, color in cards:
        with col:
            st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value {color}">{val}</div></div>', unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        # ROC Curve
        st.markdown("<div class='section'>ROC Curve</div>", unsafe_allow_html=True)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=metrics["roc_curve"]["fpr"], y=metrics["roc_curve"]["tpr"],
            mode="lines", name=f"XGBoost (AUC={metrics['auc_roc']})",
            line=dict(color="#2563eb", width=2.5)
        ))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
            line=dict(dash="dash", color="gray"), name="Random (AUC=0.5)"))
        fig_roc.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="True Positive Rate",  showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
            margin=dict(l=10,r=10,t=30,b=10))
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_r:
        # PR Curve
        st.markdown("<div class='section'>Precision-Recall Curve</div>", unsafe_allow_html=True)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=metrics["pr_curve"]["recall"], y=metrics["pr_curve"]["precision"],
            mode="lines", name=f"XGBoost (AUC={metrics['auc_pr']})",
            line=dict(color="#dc2626", width=2.5), fill="tozeroy",
            fillcolor="rgba(220,38,38,0.08)"
        ))
        fig_pr.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(title="Recall",    showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
            yaxis=dict(title="Precision", showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
            margin=dict(l=10,r=10,t=30,b=10))
        st.plotly_chart(fig_pr, use_container_width=True)

    # Feature importance
    st.markdown("<div class='section'>Feature Importance — What drives fraud predictions</div>", unsafe_allow_html=True)
    fi_df = pd.DataFrame(metrics["feature_importance"])
    fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale=["#bfdbfe","#2563eb","#1e3a8a"],
        text=fi_df["Importance"].apply(lambda x: f"{x:.3f}"))
    fig_fi.update_traces(textposition="outside")
    fig_fi.update_layout(height=460, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11),
        coloraxis_showscale=False,
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(showgrid=False, categoryorder="total ascending"),
        margin=dict(l=10,r=80,t=10,b=10))
    st.plotly_chart(fig_fi, use_container_width=True)

    # Confusion matrix
    st.markdown("<div class='section'>Confusion Matrix</div>", unsafe_allow_html=True)
    cm = metrics["cm"]
    fig_cm = px.imshow(
        [[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]],
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=["Predicted Normal","Predicted Fraud"],
        y=["Actual Normal","Actual Fraud"],
        color_continuous_scale=["#eff6ff","#1d4ed8"],
        text_auto=True,
    )
    fig_cm.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12), margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(fig_cm, use_container_width=True)

    # Why accuracy is wrong for fraud
    st.markdown("<div class='section'>Why we don't use accuracy for fraud detection</div>", unsafe_allow_html=True)
    naive_acc = (1 - metrics["fraud_rate"]/100) * 100
    for ins in [
        f"❌ A model that predicts <b>every transaction as normal</b> would get <b>{naive_acc:.1f}% accuracy</b> — but catch <b>zero fraud</b>.",
        f"✅ We use <b>ROC-AUC ({metrics['auc_roc']})</b> and <b>PR-AUC ({metrics['auc_pr']})</b> — these measure the model's ability to rank fraud correctly.",
        f"⚖️ <b>Precision vs Recall tradeoff</b>: Higher threshold = fewer false alarms but miss more fraud. Lower threshold = catch more fraud but more false alarms.",
        f"💸 <b>Cost analysis</b>: A false negative (missed fraud) costs the full transaction amount. A false positive (blocking a good customer) costs reputation + support time.",
        f"🔧 <b>SMOTE</b> was applied to balance {metrics['fraud_rate']}% fraud vs {100-metrics['fraud_rate']:.1f}% normal — without it, the model would ignore fraud entirely.",
    ]:
        st.markdown(f'<div class="insight">{ins}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 5 — URL PHISHING DETECTOR
# ════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🔗 URL Phishing Detector")
    st.markdown("<div style='color:#888;font-size:13px;margin-bottom:1.5rem'>Paste any URL to instantly check if it's legitimate or a phishing attempt. Powered by XGBoost trained on 25 URL features — no internet required.</div>", unsafe_allow_html=True)

    col_input, col_info = st.columns([2, 1])

    with col_input:
        st.markdown("**Single URL Scanner**")
        url_input = st.text_input("Paste URL here",
            placeholder="https://example.com or http://suspicious-login.tk/verify.php",
            label_visibility="collapsed")

        if st.button("🔍 Scan URL", type="primary", use_container_width=True) and url_input:
            prob, feats, flags = score_url(url_input.strip(), url_model)
            is_phish = prob >= 0.5
            risk = "🔴 HIGH RISK" if prob >= 0.7 else ("🟡 MEDIUM RISK" if prob >= 0.4 else "🟢 LOW RISK")

            if is_phish:
                st.markdown(f"""
                <div class="alert-fraud">
                  <div style="font-size:48px">⚠️</div>
                  <div class="alert-title" style="color:#dc2626">PHISHING DETECTED</div>
                  <div class="alert-prob" style="color:#dc2626">{prob*100:.1f}%</div>
                  <div style="font-size:13px;color:#888;margin-top:6px">Phishing probability · {risk}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-normal">
                  <div style="font-size:48px">✅</div>
                  <div class="alert-title" style="color:#16a34a">URL LOOKS SAFE</div>
                  <div class="alert-prob" style="color:#16a34a">{prob*100:.1f}%</div>
                  <div style="font-size:13px;color:#888;margin-top:6px">Phishing probability · {risk}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<div class='section'>Why this score? — Feature flags</div>", unsafe_allow_html=True)
            for flag in flags:
                st.markdown(f'<div class="insight">{flag}</div>', unsafe_allow_html=True)

            st.markdown("<div class='section'>URL Feature Breakdown</div>", unsafe_allow_html=True)
            feat_df = pd.DataFrame([{
                "Feature": k.replace("_"," ").title(),
                "Value":   str(v)
            } for k, v in feats.items()])
            c1, c2 = st.columns(2)
            half = len(feat_df) // 2
            with c1: st.dataframe(feat_df.iloc[:half],  use_container_width=True, hide_index=True)
            with c2: st.dataframe(feat_df.iloc[half:],  use_container_width=True, hide_index=True)

    with col_info:
        st.markdown("**What we analyse**")
        for icon, label in [
            ("🔒","HTTPS encryption"),
            ("🌐","Suspicious TLD (.tk .xyz .ml)"),
            ("📍","IP address as domain"),
            ("🔗","URL shorteners (bit.ly etc)"),
            ("🔑","Phishing keywords"),
            ("📏","URL & domain length"),
            ("🧮","Domain entropy (randomness)"),
            ("📂","Suspicious file types (.php)"),
            ("@","@ symbol in URL"),
            ("➖","Excessive hyphens in domain"),
            ("🌳","Subdomain depth"),
            ("🔡","Digit & vowel ratios"),
        ]:
            st.markdown(f"<div style='font-size:13px;padding:3px 0'>{icon} {label}</div>", unsafe_allow_html=True)

    # Batch scanner
    st.markdown("---")
    st.markdown("**Batch URL Scanner — paste up to 20 URLs (one per line)**")
    batch_input = st.text_area("", height=160,
        placeholder="https://google.com\nhttp://verify-paypal.tk/login.php\nhttps://github.com",
        label_visibility="collapsed")

    if st.button("🔍 Scan All URLs", use_container_width=True) and batch_input:
        raw_urls = [u.strip() for u in batch_input.strip().split("\n") if u.strip()][:20]
        results  = []
        with st.spinner(f"Scanning {len(raw_urls)} URLs..."):
            for url in raw_urls:
                prob, feats, flags = score_url(url, url_model)
                results.append({
                    "URL":        url[:65] + ("..." if len(url) > 65 else ""),
                    "Phishing %": round(prob * 100, 1),
                    "Risk":       "🔴 High" if prob >= 0.7 else ("🟡 Medium" if prob >= 0.4 else "🟢 Low"),
                    "Result":     "🚨 PHISHING" if prob >= 0.5 else "✅ SAFE",
                    "Top Flag":   flags[0] if flags else "—",
                })

        res_df = pd.DataFrame(results).sort_values("Phishing %", ascending=False)
        st.dataframe(res_df, use_container_width=True, hide_index=True)
        flagged = (res_df["Result"] == "🚨 PHISHING").sum()
        st.markdown(f'<div class="insight">🛡️ Scanned <b>{len(raw_urls)}</b> URLs — <b style="color:#dc2626">{flagged} phishing detected</b>, <b style="color:#16a34a">{len(raw_urls)-flagged} safe</b>.</div>', unsafe_allow_html=True)
        csv = res_df.to_csv(index=False)
        st.download_button("⬇️ Download Scan Report", csv, "url_scan_report.csv", "text/csv")

    # Quick test buttons
    st.markdown("---")
    st.markdown("**Quick test examples:**")
    col_s, col_p = st.columns(2)
    with col_s:
        st.markdown("✅ **Safe URLs to try**")
        st.code("https://github.com/torvalds/linux\nhttps://wikipedia.org/wiki/Machine_learning\nhttps://stackoverflow.com/questions")
    with col_p:
        st.markdown("⚠️ **Phishing examples to try**")
        st.code("http://verify-paypal-account.tk/login.php\nhttp://192.168.1.1/signin\nhttp://bit.ly/free-amazon-gift")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:12px'>"
    "FraudShield · XGBoost + Isolation Forest + URL Phishing Detector · Built with Python & Streamlit"
    "</div>", unsafe_allow_html=True
)
