import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

np.random.seed(42)
n = 1000

amount = np.round(np.random.lognormal(mean=7.0, sigma=0.9, size=n), 2)
hour_of_day = np.random.randint(0, 24, size=n)
is_international = np.random.binomial(1, 0.3, size=n)
distance_from_home = np.round(np.random.exponential(scale=500, size=n), 2)
previous_transactions_last_24h = np.random.randint(1, 10, size=n)

# Simple fraud rule to create labels: high amount + international + night time + many recent txns
is_fraud = ((amount > 4000) &
            (is_international == 1) &
            ((hour_of_day <= 4) | (hour_of_day >= 22)) &
            (previous_transactions_last_24h >= 4)).astype(int)

# Add 2% noise so model has to learn, not just memorize rule
mask = np.random.rand(n) < 0.02
is_fraud[mask] = 1 - is_fraud[mask]

df = pd.DataFrame({
    "amount": amount,
    "hour_of_day": hour_of_day,
    "is_international": is_international,
    "distance_from_home": distance_from_home,
    "previous_transactions_last_24h": previous_transactions_last_24h,
    "is_fraud": is_fraud
})

print("Total rows:", len(df))
print("Fraud rows:", df["is_fraud"].sum())

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

os.makedirs("apps/fraud-app/model", exist_ok=True)
joblib.dump(model, "apps/fraud-app/model/fraud_model.pkl")
print("Model saved to apps/fraud-app/model/fraud_model.pkl")

