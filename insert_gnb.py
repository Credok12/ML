"""Ajoute les cellules Naive Bayes Gaussien dans le notebook."""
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
        "id": "gnb_sklearn_title",
        "metadata": {},
        "source": [
            "## Naive Bayes Gaussien (sklearn) — Dataset EasyVisa\n",
            "\n",
            "Le classifieur Naive Bayes Gaussien suppose que les features suivent une **distribution normale** dans chaque classe, et utilise le **théorème de Bayes** pour calculer la probabilité a posteriori :\n",
            "\n",
            "$$P(y \\mid \\mathbf{x}) \\propto P(y) \\prod_{j=1}^{d} P(x_j \\mid y)$$\n",
            "\n",
            "où $P(x_j \\mid y) = \\mathcal{N}(x_j; \\hat{\\mu}_{jy}, \\hat{\\sigma}^2_{jy})$\n",
            "\n",
            "> **Note :** Contrairement à la régression logistique, Naive Bayes **n'a pas besoin de normalisation** car il modélise chaque feature indépendamment (hypothèse d'indépendance conditionnelle)."
        ]
    },
    # Code: entraînement
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gnb_sklearn_train",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.naive_bayes import GaussianNB\n",
            "\n",
            "# Entraînement du modèle Naive Bayes Gaussien\n",
            "# Pas besoin de normalisation : NB modélise la distribution de chaque feature indépendamment\n",
            "gnb = GaussianNB()\n",
            "gnb.fit(X_train, y_train)\n",
            "\n",
            "# Prédictions sur le jeu de validation\n",
            "y_pred_gnb = gnb.predict(X_val)"
        ]
    },
    # Code: métriques
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gnb_sklearn_metrics",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Métriques de performance\n",
            "print(\"=== Naive Bayes Gaussien — Résultats sur Validation ===\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_val, y_pred_gnb):.4f}\")\n",
            "print(f\"Precision: {precision_score(y_val, y_pred_gnb):.4f}\")\n",
            "print(f\"Recall:    {recall_score(y_val, y_pred_gnb):.4f}\")\n",
            "print(f\"F1-score:  {f1_score(y_val, y_pred_gnb):.4f}\")\n",
            "print()\n",
            "print(\"Classification Report:\")\n",
            "print(metrics.classification_report(y_val, y_pred_gnb, target_names=[\"Denied\", \"Certified\"]))"
        ]
    },
    # Code: confusion matrix
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gnb_sklearn_cm",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Matrice de confusion\n",
            "cm_gnb = confusion_matrix(y_val, y_pred_gnb)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(4, 4))\n",
            "im = ax.imshow(cm_gnb, cmap='Blues')\n",
            "ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Denied', 'Pred Certified'])\n",
            "ax.set_yticks([0, 1]); ax.set_yticklabels(['True Denied', 'True Certified'])\n",
            "ax.set_title(\"Naive Bayes Gaussien — Confusion Matrix\")\n",
            "for i in range(2):\n",
            "    for j in range(2):\n",
            "        ax.text(j, i, cm_gnb[i, j], ha='center', va='center', fontsize=16,\n",
            "                color='white' if cm_gnb[i, j] > cm_gnb.max() / 2 else 'black')\n",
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

print(f"OK — {len(new_cells)} cellules GNB insérées à la position {insert_idx}")
