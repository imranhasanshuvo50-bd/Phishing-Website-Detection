
import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

csv_path = project_dir / "dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(csv_path)

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Column Names:", df.columns.tolist())
print(df.head())
