import pandas as pd

df = pd.read_csv("dataset.csv", usecols=["Query", "Label"], encoding="utf-8", on_bad_lines="skip")

print("Rows and columns:", df.shape)

print("\nEmpty values:")
print(df.isnull().sum())

print("\nLabel counts:")
print(df["Label"].value_counts())

print("\nPercentage of each label:")
print((df["Label"].value_counts(normalize=True) * 100).round(1))

print("\nDuplicate rows:", df.duplicated().sum())

print("\nExamples of each label:")
for value in sorted(df["Label"].unique()):
    print(f"\n--- Label = {value} ---")
    for text in df[df["Label"] == value]["Query"].sample(5, random_state=1):
        print("  ", text[:100])
