import html
import re
import urllib.parse

import joblib
import pandas as pd


# The models from defend.py use this cleaning function, so it must exist here
# with exactly the same name and code, otherwise joblib cannot load them.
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


mine = pd.read_csv("my_samples.csv")
mine["Query"] = mine["Query"].astype(str)

versions = {
    "A": "Original model",
    "B": "+ Normalization",
    "C": "+ Adversarial training",
    "D": "Both defences",
}

table = pd.DataFrame({"Query": mine["Query"]})
for letter in versions:
    model = joblib.load(f"model_{letter}.joblib")
    table[letter] = model.predict_proba(mine["Query"])[:, 1].round(2)

flagged = table[(table[list(versions)] >= 0.5).any(axis=1)]

print("Attack score for each input that ANY model flagged (0.5 or more = flagged as attack):\n")
print(flagged.to_string(index=False))

print("\nVersions: " + ", ".join(f"{k} = {v}" for k, v in versions.items()))

print("\nInputs closest to being flagged by model D (highest scores):")
print(table.sort_values("D", ascending=False).head(10)[["Query", "D"]].to_string(index=False))
