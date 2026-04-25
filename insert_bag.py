"""Ajoute les cellules BaggingClassifier dans le notebook."""
import json

with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Trouver la cellule "### Artificielle" pour insérer juste avant
insert_idx = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell["source"])
    if "### Artificielle" in src:
        insert_idx = i
        break

if insert_idx is None:
    print("ERROR: Cellule '### Artificielle' non trouvee")
    exit(1)

print(f"Insert position: {insert_idx}")

new_cells = [
    # Markdown: titre + explication
    {
        "cell_type": "markdown",
        "id": "bag_sklearn_title",
        "metadata": {},
        "source": [
            "## Bagging Classifier (sklearn) — Dataset EasyVisa\n",
            "\n",
            "Le **Bagging** (Bootstrap Aggregating) est une méthode d'ensemble qui entraîne **plusieurs modèles** (par défaut, des arbres de décision) sur des sous-échantillons aléatoires des données, puis combine leurs prédictions par **vote majoritaire**.\n",
            "\n",
            "**Objectif :** Réduire la **variance** du modèle et limiter l'overfitting.\n",
            "\n",
            "$$\\hat{y} = \\text{mode}\\left(\\hat{y}_1, \\hat{y}_2, ..., \\hat{y}_B\\right)$$\n",
            "\n",
            "où chaque $\\hat{y}_b$ est la prédiction d'un arbre entraîné sur un échantillon bootstrap."
        ]
    },
    # Code: entraînement
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "bag_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.ensemble import BaggingClassifier\n",
            "\n",
            "# Entraînement du BaggingClassifier\n",
            "# n_estimators=100 : 100 arbres de décision entraînés sur des échantillons bootstrap\n",
            "# Pas besoin de normalisation : les arbres de décision sont insensibles à l'échelle\n",
            "bag = BaggingClassifier(n_estimators=100, random_state=1)\n",
            "bag.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_bag = bag.predict(X_val)"
        ]
    },
    # Code: métriques
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "bag_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== Bagging Classifier — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_bag):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_bag):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_bag):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_bag):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_bag, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    # Code: confusion matrix
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "bag_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_bag = confusion_matrix(y_val, y_pred_bag)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_bag, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"Bagging Classifier — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_bag[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_bag[i, j] > cm_bag.max() / 2 else 'black')\n",
            "plt.colorbar(im, ax=ax)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
]

for i, cell in enumerate(new_cells):
    nb["cells"].insert(insert_idx + i, cell)

with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"OK — {len(new_cells)} cellules Bagging insérées à la position {insert_idx}")
