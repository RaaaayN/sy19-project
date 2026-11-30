# SY19, projet 4 : détection de pneumonie sur radiographies thoraciques (PneumoniaMNIST)

Projet de l'UV SY19 (UTC, A26), en R avec un notebook R Markdown, comme l'exige le sujet.

**Question.** Peut-on distinguer une radiographie thoracique pédiatrique normale d'une radiographie de pneumonie avec les méthodes du cours, et de quoi a-t-on vraiment besoin (résolution, nombre d'images) ? Le modèle regarde-t-il les poumons ?

**Données.** [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2/v3, Yang et al., *Scientific Data* 2023, licence CC BY 4.0), dérivé de Kermany et al., *Cell* 2018. 5 856 radiographies en niveaux de gris, découpage officiel 4 708 / 524 / 624, en 28, 64 et 128 pixels. Fichiers `.npz` publiés sur [Zenodo](https://zenodo.org/records/10519652).

## Installation et reproduction
1. `Rscript requirements.R`, puis une fois `Rscript -e 'torch::install_torch()'`.
2. `Rscript src/p4_data.R` télécharge les trois résolutions dans `data/medmnist/` (100 Mo) et les met en cache en `.rds`. Test : `Rscript tests/test_p4_data.R`.
3. Les scripts `src/p4_*.R` s'exécutent depuis la racine, dans l'ordre de `PROGRESS.md`. Ils écrivent les métriques dans `reports/metrics/`, les prédictions dans `reports/preds/` et les figures dans `reports/figures/`.
4. Notebook : `Rscript -e 'rmarkdown::render("reports/projet.Rmd")'`. Rapport PDF : `Rscript -e 'rmarkdown::render("reports/rapport_p4.Rmd")'`.

Le CNN et le MLP utilisent le paquet R `torch` (libtorch, sans Python). Sur Mac Apple Silicon ils tournent sur le GPU (MPS) ; sinon sur CPU, en un temps raisonnable aux résolutions 28 et 64.

## Branches
- `projet-1-prediction-duree-energie`, `projet-2-profils-usagers`, `projet-3-fiabilite-depart`, `synthese` : sujet précédent (ACN-Data)
- `projet-4-pneumonie-radios` : ce projet
