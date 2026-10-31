from pathlib import Path
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "heart_disease_uci.csv"

dataset = fetch_ucirepo(id=45)
df = dataset.data.features.copy()
df["num"] = dataset.data.targets["num"]

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

print("Saved to:", OUT)
print("Shape:", df.shape)
print(df.head())