
import pandas as pd
from pathlib import Path

project = Path(__file__).resolve().parent.parent
csv_path = project / "dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(csv_path)

print("=== DATASET INSPECTION ===")

print("\nTotal Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nClass Distribution:")
print(df["label"].value_counts())

print("\nMissing Values:", df.isnull().sum().sum())

print("\nDuplicate URLs:", df["URL"].duplicated().sum())

print("\nUnique URLs:", df["URL"].nunique())

print("\nConflicting URL Labels:")
conflicts = df.groupby("URL")["label"].nunique()
print((conflicts > 1).sum())

print("\nLabel Values:")
print(df["label"].unique())
