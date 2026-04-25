"""Corrige les cellules Logistic Regression pour ajouter StandardScaler."""
import json

with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Trouver et remplacer la cellule d'entraînement LR
for i, cell in enumerate(nb["cells"]):
    if cell.get("id") == "lr_sklearn_title":
        # Mettre à jour le markdown pour mentionner le scaling
        cell["source"] = [
            "## Logistic Regression (sklearn) — Dataset EasyVisa\n",
            "\n",
            "La régression logistique modélise la probabilité qu'une observation appartienne à une classe via la **fonction sigmoïde** :\n",
            "\n",
            "$$P(y=1|\\mathbf{x}) = \\sigma(\\mathbf{w}^\\top \\mathbf{x} + b) = \\frac{1}{1 + e^{-(\\mathbf{w}^\\top \\mathbf{x} + b)}}$$\n",
            "\n",
            "> **Important :** La régression logistique est sensible à l'échelle des features. Il faut normaliser les données avec `StandardScaler` pour que chaque feature ait une moyenne de 0 et un écart-type de 1."
        ]
        print(f"Updated markdown cell at index {i}")

    if cell.get("id") == "lr_sklearn_train":
        cell["source"] = [
            "from sklearn.preprocessing import StandardScaler\n",
            "\n",
            "# Normalisation des features (important pour Logistic Regression)\n",
            "scaler = StandardScaler()\n",
            "X_train_scaled = scaler.fit_transform(X_train)\n",
            "X_val_scaled = scaler.transform(X_val)\n",
            "\n",
            "# Entraînement du modèle\n",
            "lr = LogisticRegression(max_iter=1000, random_state=1)\n",
            "lr.fit(X_train_scaled, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_lr = lr.predict(X_val_scaled)"
        ]
        cell["outputs"] = []
        cell["execution_count"] = None
        print(f"Updated train cell at index {i}")

with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Done")
