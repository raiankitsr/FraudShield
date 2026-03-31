import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
N = 50000  # 50k transactions (manageable size, realistic patterns)

print("Generating fraud dataset...")

# ── Time features ─────────────────────────────────────────────────────────────
start = datetime(2024, 1, 1)
timestamps = [start + timedelta(minutes=int(x)) for x in np.random.exponential(10, N).cumsum()]
hours   = np.array([t.hour for t in timestamps])
days    = np.array([t.weekday() for t in timestamps])  # 0=Mon, 6=Sun
is_night = ((hours >= 23) | (hours <= 5)).astype(int)
is_weekend = (days >= 5).astype(int)

# ── Customer & merchant ───────────────────────────────────────────────────────
customer_ids   = np.random.randint(1000, 9999, N)
merchant_cats  = np.random.choice(
    ["grocery","restaurant","online_retail","gas_station",
     "travel","electronics","atm","luxury","pharmacy","entertainment"],
    N, p=[0.20,0.15,0.20,0.10,0.08,0.07,0.05,0.05,0.05,0.05]
)

# ── Transaction amounts ───────────────────────────────────────────────────────
base_amounts = {
    "grocery": (20, 150), "restaurant": (15, 80), "online_retail": (25, 300),
    "gas_station": (30, 80), "travel": (100, 1500), "electronics": (50, 2000),
    "atm": (100, 500), "luxury": (200, 5000), "pharmacy": (10, 100),
    "entertainment": (20, 200)
}
amounts = np.array([
    np.random.uniform(*base_amounts[cat]) for cat in merchant_cats
])

# ── Behavioral features ───────────────────────────────────────────────────────
# Transaction velocity (how many txns in last hour — simulated)
velocity_1h  = np.random.poisson(1.5, N)
velocity_24h = np.random.poisson(8, N)

# Location mismatch (transaction far from usual location)
location_mismatch = np.random.choice([0, 1], N, p=[0.95, 0.05])

# Card present or not
card_present = np.random.choice([0, 1], N, p=[0.25, 0.75])

# Days since last transaction
days_since_last = np.random.exponential(2, N).clip(0, 30).round(1)

# Customer avg transaction amount (for deviation calc)
customer_avg = np.random.uniform(30, 200, N)
amount_deviation = ((amounts - customer_avg) / (customer_avg + 1)).round(3)

# ── Fraud logic (realistic rules-based) ──────────────────────────────────────
fraud_prob = np.full(N, 0.008)  # base 0.8% fraud rate

# High risk patterns
fraud_prob += is_night                              * 0.025
fraud_prob += location_mismatch                     * 0.080
fraud_prob += (card_present == 0)                   * 0.030
fraud_prob += (merchant_cats == "atm")              * 0.020
fraud_prob += (merchant_cats == "luxury")           * 0.015
fraud_prob += (merchant_cats == "electronics")      * 0.015
fraud_prob += (amounts > 1000)                      * 0.040
fraud_prob += (amounts > 2000)                      * 0.060
fraud_prob += (velocity_1h >= 3)                    * 0.050
fraud_prob += (velocity_1h >= 5)                    * 0.080
fraud_prob += (amount_deviation > 3)                * 0.040
fraud_prob += (days_since_last < 0.1)               * 0.020
fraud_prob += is_weekend * is_night                 * 0.015

# Combined high risk
fraud_prob += (
    (is_night == 1) &
    (location_mismatch == 1) &
    (card_present == 0)
).astype(float) * 0.15

fraud_prob = np.clip(fraud_prob, 0.001, 0.95)
is_fraud   = (np.random.random(N) < fraud_prob).astype(int)

print(f"Fraud rate: {is_fraud.mean()*100:.2f}% ({is_fraud.sum()} fraudulent transactions)")

# ── Build DataFrame ───────────────────────────────────────────────────────────
df = pd.DataFrame({
    "transaction_id":    [f"TXN-{str(i).zfill(8)}" for i in range(1, N+1)],
    "timestamp":         [t.strftime("%Y-%m-%d %H:%M:%S") for t in timestamps],
    "customer_id":       customer_ids,
    "merchant_category": merchant_cats,
    "amount":            amounts.round(2),
    "hour":              hours,
    "day_of_week":       days,
    "is_night":          is_night,
    "is_weekend":        is_weekend,
    "card_present":      card_present,
    "location_mismatch": location_mismatch,
    "velocity_1h":       velocity_1h,
    "velocity_24h":      velocity_24h,
    "days_since_last":   days_since_last,
    "customer_avg_amount": customer_avg.round(2),
    "amount_deviation":  amount_deviation,
    "is_fraud":          is_fraud,
})

df.to_csv("transactions.csv", index=False)
print(f"✅ Saved {N:,} transactions to transactions.csv")
print(df.head(3))
