"""Script temporaire pour explorer le dataset EasyVisa."""
import pandas as pd

data = pd.read_csv(r"c:\Users\HP\Documents\quick shart\EasyVisa.csv")

lines = []
lines.append(f"SHAPE: {data.shape}")
lines.append(f"ROWS: {len(data)}")
lines.append(f"COLS: {len(data.columns)}")
lines.append("")

lines.append("COLONNES:")
for col in data.columns:
    dtype = data[col].dtype
    nuniq = data[col].nunique()
    lines.append(f"  - {col} | dtype={dtype} | uniques={nuniq}")

lines.append("")
lines.append("TARGET (case_status):")
for val, cnt in data["case_status"].value_counts().items():
    pct = cnt / len(data) * 100
    lines.append(f"  {val}: {cnt} ({pct:.1f}%)")

lines.append("")
lines.append("VALEURS MANQUANTES:")
missing = data.isnull().sum()
if missing.sum() == 0:
    lines.append("  Aucune")
else:
    for col in data.columns:
        if missing[col] > 0:
            lines.append(f"  {col}: {missing[col]}")

lines.append("")
lines.append("VARIABLES CATEGORIELLES:")
for col in data.select_dtypes(include="object").columns:
    if col not in ["case_id", "case_status"]:
        vals = list(data[col].unique())
        lines.append(f"  {col}: {vals}")

lines.append("")
lines.append("VARIABLES NUMERIQUES:")
for col in data.select_dtypes(include=["int64", "float64"]).columns:
    mn = data[col].min()
    mx = data[col].max()
    avg = data[col].mean()
    lines.append(f"  {col}: min={mn}, max={mx}, mean={avg:.2f}")

lines.append("")
lines.append("X apres get_dummies (colonnes):")
data2 = data.copy()
data2["case_status"] = data2["case_status"].apply(lambda x: 1 if x == "Certified" else 0)
X = data2.drop(["case_status"], axis=1)
X = pd.get_dummies(X, drop_first=True)
lines.append(f"  X.shape = {X.shape}")
cols = list(X.columns)
lines.append(f"  nb cols = {len(cols)}")
# Show only non-case_id columns
non_id = [c for c in cols if not c.startswith("case_id")]
lines.append(f"  colonnes (sans case_id): {non_id}")

with open("explore_result.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Done - wrote explore_result.txt")
