# 🛡️ FraudShield — Transaction Fraud Detection System

An end-to-end fraud detection system using a dual-model ensemble:
**Isolation Forest** (unsupervised anomaly detection) + **XGBoost** (supervised classification),
with **SMOTE** to handle the extreme class imbalance of real fraud data.

## 🚀 Live Demo
[➡ Open App on Streamlit Cloud](#)

## 📊 What's Inside

### Tab 1 — Dashboard
- Fraud rate KPIs and total exposure
- Fraud by merchant category and hour of day
- Amount distribution: fraud vs normal
- Risk factor analysis (what predicts fraud)
- 5 data-backed business insights

### Tab 2 — Score Single Transaction
- Real-time fraud scoring in under 1 second
- Fraud probability gauge chart
- Anomaly score from Isolation Forest
- Personalised action recommendations

### Tab 3 — Batch Analysis
- Risk segmentation: High / Medium / Low
- Probability distribution chart
- Download fraud report as CSV

### Tab 4 — Model Insights
- ROC Curve and Precision-Recall Curve
- Feature importance chart
- Confusion matrix
- Why accuracy is wrong for fraud (client education)

## 🧠 Model Architecture
```
Transactions → Feature Engineering → StandardScaler
                                           ↓
                              Isolation Forest (anomaly score)
                                           ↓
                         XGBoost on SMOTE-balanced data
                         (uses anomaly score as a feature)
                                           ↓
                              Final fraud probability
```

## ⚡ Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/fraudshield.git
cd fraudshield

pip install -r requirements.txt

# Step 1 — generate data
python generate_data.py

# Step 2 — train model
python train_model.py

# Step 3 — run app
streamlit run app.py
```

## ☁️ Deploy Free
Push to GitHub (include all .pkl, .json, .csv files) → share.streamlit.io → Deploy ✅

## 🛠 Tech Stack
Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Streamlit · Plotly

---
Built for Upwork portfolio · [Hire me](#)
