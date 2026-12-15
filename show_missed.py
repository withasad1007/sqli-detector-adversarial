import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

# Load the same data the same way as train.py
df = pd.read_csv("dataset.csv", usecols=["Query", "Label"], encoding="utf-8", on_bad_lines="skip")
df = df.dropna()
df["Query"] = df["Query"].astype(str)
df = df.drop_duplicates()

X_train, X_test, y_train, y_test = train_test_split(
    df["Query"], df["Label"], test_size=0.2, random_state=42, stratify=df["Label"]
)

# Load the saved model (no training again)
model = joblib.load("sqli_model.joblib")
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]  # how sure the model is that it's an attack (0 to 1)

results = pd.DataFrame({"Query": X_test, "Real": y_test, "Predicted": pred, "AttackScore": prob.round(3)})

missed = results[(results["Real"] == 1) & (results["Predicted"] == 0)]
false_alarms = results[(results["Real"] == 0) & (results["Predicted"] == 1)]

print(f"=== {len(missed)} MISSED ATTACKS (model said normal) ===")
for _, row in missed.iterrows():
    print(f"[score {row.AttackScore}]  {row.Query[:120]}")

print(f"\n=== {len(false_alarms)} FALSE ALARMS (model said attack) ===")
for _, row in false_alarms.iterrows():
    print(f"[score {row.AttackScore}]  {row.Query[:120]}")
