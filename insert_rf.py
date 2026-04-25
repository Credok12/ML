"""Ajoute les cellules RandomForestClassifier dans le notebook."""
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
        "id": "rf_sklearn_title",
        "metadata": {},
        "source": [
            "## Random Forest (sklearn) — Dataset EasyVisa\n",
            "\n",
            "Le **Random Forest** est une amélioration du Bagging : il entraîne aussi plusieurs arbres de décision, mais ajoute une **sélection aléatoire de features** à chaque split. Cela **décorrèle** les arbres entre eux et améliore la généralisation.\n",
            "\n",
            "**Différence avec le Bagging classique :**\n",
            "- Bagging : chaque arbre peut utiliser **toutes** les features à chaque split\n",
            "- Random Forest : chaque arbre ne considère qu'un **sous-ensemble aléatoire** de features (par défaut $\\sqrt{d}$ features)\n",
            "\n",
            "Cette contrainte réduit la corrélation entre les arbres, ce qui rend l'agrégation (vote majoritaire) plus efficace."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.ensemble import RandomForestClassifier\n",
            "\n",
            "# Entraînement du Random Forest\n",
            "# n_estimators=100 : 100 arbres, chacun avec une sélection aléatoire de features\n",
            "rf = RandomForestClassifier(n_estimators=100, random_state=1)\n",
            "rf.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_rf = rf.predict(X_val)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== Random Forest — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_rf):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_rf):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_rf):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_rf):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_rf, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_rf = confusion_matrix(y_val, y_pred_rf)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_rf, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"Random Forest — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_rf[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_rf[i, j] > cm_rf.max() / 2 else 'black')\n",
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

print(f"OK — {len(new_cells)} cellules RF insérées à la position {insert_idx}")
