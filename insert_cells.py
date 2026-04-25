"""Script pour ajouter les cellules Logistic Regression dans le notebook."""
import json

# Lire le notebook
with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Trouver l'index de la cellule "### Artificielle"
insert_idx = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell["source"])
    if "### Artificielle" in src:
        insert_idx = i
        break

if insert_idx is None:
    print("ERROR: Cellule '### Artificielle' non trouvee")
    exit(1)

print(f"Insert position: before cell {insert_idx}")
print(f"Cell content: {''.join(nb['cells'][insert_idx]['source'][:30])}")

# Cellules à insérer
new_cells = [
    # Markdown: titre
    {
        "cell_type": "markdown",
        "id": "lr_sklearn_title",
        "metadata": {},
        "source": [
            "## Logistic Regression (sklearn) — Dataset EasyVisa\n",
            "\n",
            "La régression logistique modélise la probabilité qu'une observation appartienne à une classe via la **fonction sigmoïde** appliquée à une combinaison linéaire des features :\n",
            "\n",
            "$$P(y=1|\\mathbf{x}) = \\sigma(\\mathbf{w}^\\top \\mathbf{x} + b) = \\frac{1}{1 + e^{-(\\mathbf{w}^\\top \\mathbf{x} + b)}}$$\n",
            "\n",
            "Contrairement à l'implémentation manuelle sur les données artificielles, ici on utilise `sklearn` sur le dataset réel **EasyVisa**."
        ]
    },
    # Code: entraînement
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Entraînement du modèle Logistic Regression\n",
            "lr = LogisticRegression(max_iter=1000, random_state=1)\n",
            "lr.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_lr = lr.predict(X_val)"
        ]
    },
    # Code: métriques
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== Logistic Regression — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_lr):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_lr):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_lr):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_lr):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_lr, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    # Code: confusion matrix
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_lr = confusion_matrix(y_val, y_pred_lr)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_lr, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"Logistic Regression — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_lr[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_lr[i, j] > cm_lr.max() / 2 else 'black')\n",
            "plt.colorbar(im, ax=ax)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    # Code: cross-validation
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_sklearn_cv",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Cross-validation (5-fold) pour vérifier la stabilité du modèle\n",
            "cv_scores_lr = cross_val_score(lr, X_train, y_train, cv=5, scoring='accuracy')\n",
            "print(f\"Cross-validation accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})\")\n",
            "print(f\"Scores par fold: {[f'{s:.4f}' for s in cv_scores_lr]}\")"
        ]
    },
]

# Insérer les cellules
for i, cell in enumerate(new_cells):
    nb["cells"].insert(insert_idx + i, cell)

# Sauvegarder
with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"OK — {len(new_cells)} cellules insérées à la position {insert_idx}")
