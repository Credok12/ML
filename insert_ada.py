"""Ajoute les cellules AdaBoostClassifier dans le notebook."""
import json

with open(r"c:\Users\HP\Documents\Cours\L4\ML\classification_main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

insert_idx = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell["source"])
    if "### Artificielle" in src:
        insert_idx = i
        break

if insert_idx is None:
    print("ERROR: Cellule '### Artificielle' non trouvee")
    exit(1)

new_cells = [
    {
        "cell_type": "markdown",
        "id": "ada_sklearn_title",
        "metadata": {},
        "source": [
            "## AdaBoost Classifier (sklearn) — Dataset EasyVisa\n",
            "\n",
            "**AdaBoost** (Adaptive Boosting) est une méthode d'ensemble qui entraîne des **classifieurs faibles** (stumps = arbres à 1 seul niveau) de manière **séquentielle**. À chaque itération, le modèle se concentre davantage sur les **échantillons mal classés** par les itérations précédentes.\n",
            "\n",
            "$$H(\\mathbf{x}) = \\text{sign}\\left(\\sum_{t=1}^{T} \\alpha_t \\cdot h_t(\\mathbf{x})\\right)$$\n",
            "\n",
            "où $\\alpha_t$ est le poids attribué au classifieur $h_t$ selon sa performance : plus il est précis, plus son vote pèse dans la décision finale."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "ada_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.ensemble import AdaBoostClassifier\n",
            "\n",
            "# Entraînement du AdaBoost\n",
            "# n_estimators=100 : 100 stumps entraînés séquentiellement\n",
            "# Chaque itération corrige les erreurs des précédentes\n",
            "ada = AdaBoostClassifier(n_estimators=100, random_state=1)\n",
            "ada.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_ada = ada.predict(X_val)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "ada_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== AdaBoost Classifier — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_ada):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_ada):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_ada):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_ada):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_ada, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "ada_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_ada = confusion_matrix(y_val, y_pred_ada)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_ada, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"AdaBoost — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_ada[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_ada[i, j] > cm_ada.max() / 2 else 'black')\n",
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

print(f"OK — {len(new_cells)} cellules AdaBoost insérées à la position {insert_idx}")
