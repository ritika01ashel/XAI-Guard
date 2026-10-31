from pathlib import Path
import pandas as pd

pd.set_option("display.width", 200)

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "raw" / "heart_disease_uci.csv")

print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nOriginal target 'num' counts:\n",
      df["num"].value_counts().sort_index())

df["target"] = (df["num"] > 0).astype(int)
print("\nBinary target (0 = no disease, 1 = disease):\n",
      df["target"].value_counts().sort_index())
print("\nSummary statistics:\n", df.describe().T)