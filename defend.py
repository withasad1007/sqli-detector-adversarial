import html
import random
import re
import urllib.parse

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

random.seed(42)

# =====================================================================
# 1. Same data and same split as train.py
# =====================================================================
df = pd.read_csv("dataset.csv", usecols=["Query", "Label"], encoding="utf-8", on_bad_lines="skip")
df = df.dropna()
df["Query"] = df["Query"].astype(str)
df = df.drop_duplicates()

X_train, X_test, y_train, y_test = train_test_split(
    df["Query"], df["Label"], test_size=0.2, random_state=42, stratify=df["Label"]
)

# =====================================================================
# 2. The disguise tricks (same as evade.py)
# =====================================================================
KEYWORDS = ["select", "union", "insert", "update", "delete", "drop", "where", "from", "and", "or", "sleep", "exec"]


def random_case(s):
    return "".join(c.upper() if random.random() < 0.5 else c.lower() for c in s)


def comments_for_spaces(s):
    return re.sub(r"\s+", "/**/", s.strip())


def url_encode(s):
    return urllib.parse.quote(s, safe="")


def html_quotes(s):
    return s.replace("'", "&apos;").replace('"', "&quot;")


def tabs_for_spaces(s):
    return re.sub(r" +", lambda m: random.choice(["\t", "\n", "\t\t"]), s)


def versioned_keywords(s):
    pattern = r"\b(" + "|".join(KEYWORDS) + r")\b"
    return re.sub(pattern, lambda m: f"/*!{m.group(0)}*/", s, flags=re.IGNORECASE)


def combo(s):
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

# Tricks the model is allowed to SEE during adversarial training.
# URL encoding is kept hidden on purpose, to test whether the defence
# also works against a trick it has never seen.
TRAINING_TRICKS = [comments_for_spaces, tabs_for_spaces, html_quotes, versioned_keywords]

# =====================================================================
# 3. Defence 1: clean (normalize) every input before the model sees it
# =====================================================================
def normalize(s):
    s = str(s)
    # Decode URL and HTML encoding, several times in case it was encoded twice
    for _ in range(3):
        decoded = html.unescape(urllib.parse.unquote_plus(s))
        if decoded == s:
            break
        s = decoded

    # Turn SQL comments into spaces, but keep the keyword inside MySQL /*!...*/ comments
    def comment_to_space(m):
        text = m.group(0)
        if text.startswith("/*!"):
            inner = re.sub(r"^\d+", "", text[3:-2])  # /*!50000union*/ -> union
            return " " + inner + " "
        return " "

    s = re.sub(r"/\*.*?\*/", comment_to_space, s, flags=re.S)

    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()  # tabs/newlines/many spaces -> one space
    return s


def build_model(use_normalize):
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 4),
        lowercase=True,
        max_features=50000,
        preprocessor=normalize if use_normalize else None,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", LogisticRegression(max_iter=1000))])


# =====================================================================
# 4. Defence 2: adversarial training (add disguised attacks to training data)
# =====================================================================
train_attacks = X_train[y_train == 1].tolist()
extra = [trick(a) for a in train_attacks for trick in TRAINING_TRICKS]
X_train_adv = pd.concat([X_train, pd.Series(extra)], ignore_index=True)
y_train_adv = pd.concat([y_train, pd.Series([1] * len(extra))], ignore_index=True)
print(f"Adversarial training adds {len(extra)} disguised attacks to the training data.\n")

# =====================================================================
# 5. Train 4 versions and compare them
# =====================================================================
versions = {
    "A. Original model": (build_model(False), X_train, y_train),
    "B. + Normalization": (build_model(True), X_train, y_train),
    "C. + Adversarial training": (build_model(False), X_train_adv, y_train_adv),
    "D. Both defences": (build_model(True), X_train_adv, y_train_adv),
}

test_attacks = X_test[y_test == 1].tolist()

summary = []
evasion_table = {}
for name, (model, Xtr, ytr) in versions.items():
    print(f"Training {name} ...")
    model.fit(Xtr, ytr)

    # Normal test performance (no disguises)
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    summary.append({
        "Version": name,
        "Clean accuracy %": round(100 * accuracy_score(y_test, pred), 2),
        "False alarms": int(fp),
        "Missed attacks": int(fn),
    })

    # Evasion rate for each trick
    evasion_table[name] = {}
    for trick_name, trick in TRICKS.items():
        random.seed(7)  # same disguises for every version, so the comparison is fair
        disguised = [trick(a) for a in test_attacks]
        missed = (model.predict(disguised) == 0).mean()
        evasion_table[name][trick_name] = round(100 * missed, 1)

    joblib.dump(model, f"model_{name[0]}.joblib")

print("\n=== Clean test results (no disguises) ===")
print(pd.DataFrame(summary).to_string(index=False))

evasion = pd.DataFrame(evasion_table)
evasion.index.name = "Evasion rate % (lower is better)"
print("\n=== Evasion rate % for each trick (lower is better) ===")
print(evasion.to_string())
print("\nNote: URL encoding was NOT used in adversarial training (unseen trick).")

# =====================================================================
# 6. Your own AK Mandix samples: do any defences cause false alarms?
# =====================================================================
try:
    mine = pd.read_csv("my_samples.csv")
    mine["Query"] = mine["Query"].astype(str)
    print("\n=== Your AK Mandix samples ===")
    for name, (model, _, _) in versions.items():
        pred = model.predict(mine["Query"])
        wrong = (pred != mine["Label"]).sum()
        print(f"{name}: {wrong} wrong out of {len(mine)}")
except FileNotFoundError:
    print("\n(my_samples.csv not found yet - skipping)")

pd.DataFrame(summary).to_csv("defence_summary.csv", index=False)
evasion.to_csv("defence_evasion.csv")
print("\nSaved defence_summary.csv and defence_evasion.csv")
