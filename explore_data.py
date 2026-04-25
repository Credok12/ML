"""Script temporaire pour explorer le dataset EasyVisa."""
import pandas as pd

data = pd.read_csv(r"c:\Users\HP\Documents\quick shart\EasyVisa.csv")

print("=" * 60)
print("SHAPE:", data.shape)
print("=" * 60)

print("\nCOLONNES:")
for col in data.columns:
    dtype = data[col].dtype
    nuniq = data[col].nunique()
    print(f"  - {col} (dtype={dtype}, uniques={nuniq})")

print("\nTARGET (case_status):")
for val, cnt in data["case_status"].value_counts().items():
    pct = cnt / len(data) * 100
    print(f"  {val}: {cnt} ({pct:.1f}%)")

print("\nVALEURS MANQUANTES:")
missing = data.isnull().sum()
if missing.sum() == 0:
    print("  Aucune valeur manquante")
else:
    for col in data.columns:
        if missing[col] > 0:
            print(f"  {col}: {missing[col]}")

print("\nVARIABLES CATEGORIELLES:")
for col in data.select_dtypes(include="object").columns:
    if col not in ["case_id", "case_status"]:
        vals = list(data[col].unique())
        print(f"  {col}: {vals}")

print("\nVARIABLES NUMERIQUES:")
for col in data.select_dtypes(include=["int64", "float64"]).columns:
    mn = data[col].min()
    mx = data[col].max()
    avg = data[col].mean()
    print(f"  {col}: min={mn}, max={mx}, mean={avg:.2f}")

print("\nAPRES PREPARATION (comme dans le notebook):")
data["case_status"] = data["case_status"].apply(lambda x: 1 if x == "Certified" else 0)
X = data.drop(["case_status"], axis=1)
y = data["case_status"]
X = pd.get_dummies(X, drop_first=True)
print(f"  X.shape = {X.shape}")
print(f"  Colonnes de X: {list(X.columns)}")
print(f"  y distribution: 1={y.sum()}, 0={len(y)-y.sum()}")
