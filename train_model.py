import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    f1_score, precision_score, recall_score
)
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from imblearn.over_sampling import SMOTE

print("=" * 60)
print("  FRAUD DETECTION — MODEL TRAINING PIPELINE")
print("=" * 60)

# ── Load data ─────────────────────────────────────────────────
df = pd.read_csv("transactions.csv")
print(f"\n✅ Loaded {len(df):,} transactions")
print(f"   Fraud: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")
print(f"   Normal: {(df['is_fraud']==0).sum():,} ({(df['is_fraud']==0).mean()*100:.2f}%)")

# ── Feature engineering ───────────────────────────────────────
df2 = df.copy()

# Encode merchant category
le = LabelEncoder()
df2["merchant_cat_enc"] = le.fit_transform(df2["merchant_category"])

# Additional features
df2["amount_log"]       = np.log1p(df2["amount"])
df2["high_amount"]      = (df2["amount"] > 500).astype(int)
df2["very_high_amount"] = (df2["amount"] > 1500).astype(int)
df2["high_velocity"]    = (df2["velocity_1h"] >= 3).astype(int)
df2["risky_combo"]      = (
    (df2["is_night"] == 1) &
    (df2["location_mismatch"] == 1) &
    (df2["card_present"] == 0)
).astype(int)
df2["weekend_night"]    = (df2["is_night"] & df2["is_weekend"]).astype(int)
df2["abs_deviation"]    = df2["amount_deviation"].abs()

FEATURES = [
    "amount", "amount_log", "hour", "day_of_week",
    "is_night", "is_weekend", "card_present", "location_mismatch",
    "velocity_1h", "velocity_24h", "days_since_last",
    "customer_avg_amount", "amount_deviation", "abs_deviation",
    "merchant_cat_enc", "high_amount", "very_high_amount",
    "high_velocity", "risky_combo", "weekend_night"
]

X = df2[FEATURES]
y = df2["is_fraud"]

# Scale for Isolation Forest
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Train / test split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train_sc, X_test_sc = scaler.transform(X_train), scaler.transform(X_test)

print(f"\n📊 Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"   Train fraud: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")

# ── Step 1: Isolation Forest (unsupervised anomaly detection) ──
print("\n🌲 Training Isolation Forest (anomaly detection)...")
iso_forest = IsolationForest(
    n_estimators=200,
    contamination=df["is_fraud"].mean(),
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train_sc)

# Anomaly scores (-1=anomaly, 1=normal) → convert to 0-1 probability
iso_scores_train = -iso_forest.score_samples(X_train_sc)
iso_scores_test  = -iso_forest.score_samples(X_test_sc)

# Normalize to 0-1
iso_min, iso_max = iso_scores_train.min(), iso_scores_train.max()
iso_prob_train   = (iso_scores_train - iso_min) / (iso_max - iso_min)
iso_prob_test    = (iso_scores_test  - iso_min) / (iso_max - iso_min)

iso_auc = roc_auc_score(y_test, iso_prob_test)
print(f"   Isolation Forest ROC-AUC: {iso_auc:.3f}")

# ── Step 2: SMOTE to handle class imbalance ───────────────────
print("\n⚖️  Applying SMOTE to balance classes...")
# Add isolation forest score as a feature for XGBoost
X_train_aug = X_train.copy()
X_train_aug["iso_score"] = iso_prob_train

smote = SMOTE(random_state=42, k_neighbors=5)
X_resampled, y_resampled = smote.fit_resample(X_train_aug, y_train)
print(f"   Before SMOTE: {y_train.sum():,} fraud / {(y_train==0).sum():,} normal")
print(f"   After  SMOTE: {y_resampled.sum():,} fraud / {(y_resampled==0).sum():,} normal")

# ── Step 3: XGBoost on SMOTE-balanced data ────────────────────
print("\n🚀 Training XGBoost classifier...")
X_test_aug = X_test.copy()
X_test_aug["iso_score"] = iso_prob_test

xgb_model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=1,
    random_state=42,
    eval_metric="aucpr",
    verbosity=0,
)
xgb_model.fit(
    X_resampled, y_resampled,
    eval_set=[(X_test_aug, y_test)],
    verbose=False
)

y_pred_prob = xgb_model.predict_proba(X_test_aug)[:, 1]
y_pred      = (y_pred_prob >= 0.5).astype(int)

# ── Evaluate ──────────────────────────────────────────────────
auc_roc = roc_auc_score(y_test, y_pred_prob)
auc_pr  = average_precision_score(y_test, y_pred_prob)
f1      = f1_score(y_test, y_pred)
prec    = precision_score(y_test, y_pred)
rec     = recall_score(y_test, y_pred)
cm      = confusion_matrix(y_test, y_pred)

print(f"\n📈 FINAL MODEL RESULTS")
print(f"   ROC-AUC:          {auc_roc:.4f}")
print(f"   PR-AUC:           {auc_pr:.4f}")
print(f"   F1 Score:         {f1:.4f}")
print(f"   Precision:        {prec:.4f}")
print(f"   Recall:           {rec:.4f}")
print(f"\n   Confusion Matrix:")
print(f"   TN={cm[0,0]:,}  FP={cm[0,1]:,}")
print(f"   FN={cm[1,0]:,}  TP={cm[1,1]:,}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Normal','Fraud'])}")

# ── Precision-Recall curve data ───────────────────────────────
precision_curve, recall_curve, thresholds = precision_recall_curve(y_test, y_pred_prob)
fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_prob)

# Feature importance
fi = pd.DataFrame({
    "Feature":    X_resampled.columns.tolist(),
    "Importance": xgb_model.feature_importances_
}).sort_values("Importance", ascending=False)

print(f"\n🔑 Top 10 Features:")
print(fi.head(10).to_string(index=False))

# ── Save everything ───────────────────────────────────────────
with open("xgb_model.pkl",  "wb") as f: pickle.dump(xgb_model,  f)
with open("iso_model.pkl",  "wb") as f: pickle.dump(iso_forest,  f)
with open("scaler.pkl",     "wb") as f: pickle.dump(scaler,      f)
with open("le_merchant.pkl","wb") as f: pickle.dump(le,          f)

# Test predictions for demo
X_test_orig = df.iloc[X_test.index].copy()
X_test_orig["fraud_probability"] = (y_pred_prob * 100).round(2)
X_test_orig["fraud_prediction"]  = np.where(y_pred == 1, "🚨 FRAUD", "✅ NORMAL")
X_test_orig["risk_level"]        = pd.cut(
    y_pred_prob,
    bins=[0, 0.3, 0.6, 1.0],
    labels=["🟢 Low", "🟡 Medium", "🔴 High"]
)
X_test_orig.to_csv("predictions_demo.csv", index=False)

# Save metrics
metrics = {
    "auc_roc":   round(auc_roc, 4),
    "auc_pr":    round(auc_pr,  4),
    "f1":        round(f1,      4),
    "precision": round(prec,    4),
    "recall":    round(rec,     4),
    "fraud_rate":round(df["is_fraud"].mean()*100, 2),
    "total_txns":len(df),
    "cm":        cm.tolist(),
    "features":  X_resampled.columns.tolist(),
    "feature_importance": fi.head(15).to_dict(orient="records"),
    "pr_curve": {
        "precision": precision_curve[::10].tolist(),
        "recall":    recall_curve[::10].tolist(),
    },
    "roc_curve": {
        "fpr": fpr[::10].tolist(),
        "tpr": tpr[::10].tolist(),
    },
    "iso_auc":    round(iso_auc, 3),
    "iso_min":    float(iso_min),
    "iso_max":    float(iso_max),
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f)

print("\n✅ Saved: xgb_model.pkl, iso_model.pkl, scaler.pkl, le_merchant.pkl")
print("✅ Saved: metrics.json, predictions_demo.csv")
print("\n🎉 Training complete!")
