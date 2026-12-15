import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---------- 1. Load and clean ----------
df = pd.read_csv("dataset.csv", usecols=["Query", "Label"], encoding="utf-8", on_bad_lines="skip")
df = df.dropna()
df["Query"] = df["Query"].astype(str)
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows. Using {len(df)} rows.")

X = df["Query"]   # the input text
y = df["Label"]   # the answer: 0 = normal, 1 = attack

# ---------- 2. Split into training and testing data ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training rows: {len(X_train)}, Testing rows: {len(X_test)}")

# ---------- 3. Build the model ----------
model = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=True, max_features=50000)),
    ("clf", LogisticRegression(max_iter=1000)),
])

# ---------- 4. Train ----------
model.fit(X_train, y_train)

# ---------- 5. Test on data the model has never seen ----------
pred = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
print("\nDetailed report:")
print(classification_report(y_test, pred, target_names=["Normal", "Attack"]))
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

# ---------- 6. Test on YOUR AK Mandix samples ----------
try:
    mine = pd.read_csv("my_samples.csv")
    mine["Query"] = mine["Query"].astype(str)
    mine_pred = model.predict(mine["Query"])
    mine["Predicted"] = mine_pred
    wrong = mine[mine["Predicted"] != mine["Label"]]
    print(f"\nYour samples: {len(mine)} total, {len(wrong)} wrong")
    if len(wrong):
        print("Wrongly flagged inputs (false alarms):")
        print(wrong[["Query", "Label", "Predicted"]].to_string(index=False))
except FileNotFoundError:
    print("\n(my_samples.csv not found yet - skipping)")

# ---------- 7. Save the trained model ----------
joblib.dump(model, "sqli_model.joblib")
print("\nModel saved as sqli_model.joblib")
