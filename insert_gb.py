"""Ajoute les cellules GradientBoostingClassifier dans le notebook."""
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
    print("ERROR")
    exit(1)

new_cells = [
    {
        "cell_type": "markdown",
        "id": "gb_sklearn_title",
        "metadata": {},
        "source": [
            "## Gradient Boosting Classifier (sklearn) — Dataset EasyVisa\n",
            "\n",
            "Le **Gradient Boosting** est une méthode d'ensemble qui entraîne des arbres de décision de manière **séquentielle**, chaque arbre cherchant à corriger le **résidu** (l'erreur) du modèle précédent. Contrairement à AdaBoost qui pondère les échantillons, le Gradient Boosting optimise directement une **fonction de perte** par descente de gradient.\n",
            "\n",
            "$$F_m(\\mathbf{x}) = F_{m-1}(\\mathbf{x}) + \\eta \\cdot h_m(\\mathbf{x})$$\n",
            "\n",
            "où $h_m$ est un arbre entraîné sur les résidus de $F_{m-1}$, et $\\eta$ est le learning rate qui contrôle la contribution de chaque arbre."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gb_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.ensemble import GradientBoostingClassifier\n",
            "\n",
            "# Entraînement du Gradient Boosting\n",
            "# n_estimators=100 : 100 arbres entraînés séquentiellement sur les résidus\n",
            "# learning_rate=0.1 : contrôle la contribution de chaque arbre\n",
            "gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=1)\n",
            "gb.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_gb = gb.predict(X_val)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gb_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== Gradient Boosting — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_gb):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_gb):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_gb):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_gb):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_gb, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gb_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_gb = confusion_matrix(y_val, y_pred_gb)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_gb, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"Gradient Boosting — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_gb[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_gb[i, j] > cm_gb.max() / 2 else 'black')\n",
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

print(f"OK — {len(new_cells)} cellules GB insérées à la position {insert_idx}")
