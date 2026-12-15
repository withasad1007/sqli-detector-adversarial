import random
import urllib.parse
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

random.seed(42)

# ---------- 1. Same data and same test split as train.py ----------
df = pd.read_csv("dataset.csv", usecols=["Query", "Label"], encoding="utf-8", on_bad_lines="skip")
df = df.dropna()
df["Query"] = df["Query"].astype(str)
df = df.drop_duplicates()

X_train, X_test, y_train, y_test = train_test_split(
    df["Query"], df["Label"], test_size=0.2, random_state=42, stratify=df["Label"]
)

model = joblib.load("sqli_model.joblib")

# ---------- 2. Pick attacks the model currently CATCHES ----------
attacks = X_test[y_test == 1]
caught = attacks[model.predict(attacks) == 1].tolist()
print(f"Attacks in test set: {len(attacks)}, caught by the model: {len(caught)}")
print("We will now disguise these caught attacks and see how many slip through.\n")

# ---------- 3. Disguise tricks (each one changes how the attack LOOKS) ----------
KEYWORDS = ["select", "union", "insert", "update", "delete", "drop", "where", "from", "and", "or", "sleep", "exec"]


def random_case(s):
    # sElEcT instead of select
    return "".join(c.upper() if random.random() < 0.5 else c.lower() for c in s)


def comments_for_spaces(s):
    # select/**/*/**/from instead of select * from
    return re.sub(r"\s+", "/**/", s.strip())


def url_encode(s):
    # ' becomes %27, space becomes %20 ...
    return urllib.parse.quote(s, safe="")


def html_quotes(s):
    # ' becomes &apos;  and " becomes &quot;
    return s.replace("'", "&apos;").replace('"', "&quot;")


def tabs_for_spaces(s):
    # tabs and newlines instead of normal spaces
    return re.sub(r" +", lambda m: random.choice(["\t", "\n", "\t\t"]), s)


def versioned_keywords(s):
    # MySQL trick: /*!select*/ still runs as select in MySQL
    pattern = r"\b(" + "|".join(KEYWORDS) + r")\b"
    return re.sub(pattern, lambda m: f"/*!{m.group(0)}*/", s, flags=re.IGNORECASE)


def combo(s):
    # several tricks together
    return comments_for_spaces(random_case(s))


TRICKS = {
    "Random case": random_case,
    "Comments instead of spaces": comments_for_spaces,
    "URL encoding": url_encode,
    "HTML-encoded quotes": html_quotes,
    "Tabs/newlines instead of spaces": tabs_for_spaces,
    "MySQL versioned comments": versioned_keywords,
    "Random case + comments": combo,
}

# ---------- 4. Test each trick ----------
rows = []
examples = {}
for name, trick in TRICKS.items():
    disguised = [trick(a) for a in caught]
    pred = model.predict(disguised)
    scores = model.predict_proba(disguised)[:, 1]
    slipped = int((pred == 0).sum())
    rows.append({
        "Trick": name,
        "Slipped through": slipped,
        "Evasion rate %": round(100 * slipped / len(caught), 1),
        "Avg attack score": round(float(scores.mean()), 3),
    })
    # keep one example that fooled the model, if any
    for orig, d, p in zip(caught, disguised, pred):
        if p == 0:
            examples[name] = (orig, d)
            break

results = pd.DataFrame(rows).sort_values("Evasion rate %", ascending=False)
print(results.to_string(index=False))

print("\nOne example that fooled the model for each trick:")
for name, (orig, d) in examples.items():
    print(f"\n[{name}]")
    print("  original :", orig[:90])
    print("  disguised:", d[:90].replace("\n", "\\n").replace("\t", "\\t"))

results.to_csv("evasion_results.csv", index=False)
print("\nSaved results to evasion_results.csv")
