
import pandas as pd
from pathlib import Path

project = Path(__file__).resolve().parent.parent

input_path = project / "dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv"
output_path = project / "dataset" / "cleaned_urls.csv"

df = pd.read_csv(input_path)

# Keep one row per URL
df = df.drop_duplicates(subset=["URL"], keep="first")

# Keep raw URL and target label
cleaned = df[["URL", "label"]].copy()

cleaned.to_csv(output_path, index=False)

print("Cleaned Dataset:", len(cleaned))
print("Phishing URLs:", (cleaned["label"] == 0).sum())
print("Legitimate URLs:", (cleaned["label"] == 1).sum())
print("Saved to:", output_path)
