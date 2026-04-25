"""Logistic Regression sur EasyVisa — script de test."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─── 1. Charger et préparer les données ───
data = pd.read_csv(r"c:\Users\HP\Documents\quick shart\EasyVisa.csv")
data["case_status"] = data["case_status"].apply(lambda x: 1 if x == "Certified" else 0)

X = data.drop(["case_status", "case_id"], axis=1)
y = data["case_status"]

X = pd.get_dummies(X, drop_first=True)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.30, random_state=1, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_val, y_val, test_size=0.1, random_state=1, stratify=y_val
)

print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
print(f"Features: {list(X.columns)}")
print()

# ─── 2. Entraîner Logistic Regression ───
lr = LogisticRegression(max_iter=1000, random_state=1)
lr.fit(X_train, y_train)

# ─── 3. Prédictions sur validation ───
y_pred_val = lr.predict(X_val)

# ─── 4. Métriques ───
acc = accuracy_score(y_val, y_pred_val)
prec = precision_score(y_val, y_pred_val)
rec = recall_score(y_val, y_pred_val)
f1 = f1_score(y_val, y_pred_val)
cm = confusion_matrix(y_val, y_pred_val)

print("=== Logistic Regression — Résultats sur Validation ===")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print()
print("Confusion Matrix:")
print(cm)
print()
print("Classification Report:")
print(classification_report(y_val, y_pred_val, target_names=["Denied", "Certified"]))

# ─── 5. Cross-validation sur train ───
cv_scores = cross_val_score(lr, X_train, y_train, cv=5, scoring="accuracy")
print(f"Cross-validation (5-fold) accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"CV scores: {[f'{s:.4f}' for s in cv_scores]}")
