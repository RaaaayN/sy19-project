# Finir l'investigation 1 (128 px) sur Google Colab

Il reste 19 apprentissages sur 108 (128 px : CNN tirage 3 à 25 %, puis 50 % et 100 % × 3 modèles × 3 tirages). Aucune modification du code n'est nécessaire : `src/p4_nn.R` choisit déjà le GPU CUDA quand il n'y a pas de MPS.

## Fichiers
- `sy19-p4-colab.zip` : `src/`, `requirements.R`, `reports/metrics/` (dont le CSV à 89 lignes et les hyperparamètres retenus à 64 px). Les données ne sont pas dedans : le script les télécharge depuis Zenodo.
- `sy19_p4_colab.ipynb` : notebook R prêt à importer.

Les deux sont aussi dans `sy19-p4/colab/` sur ton Mac.

## Étapes
1. Ouvrir https://colab.research.google.com, Fichier > Importer le notebook > `sy19_p4_colab.ipynb`.
2. Exécution > Modifier le type d'exécution : langage **R**, accélérateur **GPU T4**. Enregistrer.
3. Panneau Fichiers (icône dossier à gauche) > Importer > `sy19-p4-colab.zip` (il doit être dans `/content`).
4. Exécuter les cellules dans l'ordre :
   - dézippage et vérification du GPU (`nvidia-smi`) ;
   - installation des paquets (5 à 10 min) : e1071, ranger, irlba, pROC, et torch en binaire précompilé CUDA 12.4 ;
   - test : `cuda_is_available()` doit renvoyer `TRUE`. Sinon, suivre la cellule de secours (`install_torch()` avec `CUDA=12.4`, puis redémarrer la session) ;
   - téléchargement des données 128 px ;
   - boucle de reprise : un `Rscript` par condition, le script saute ce qui est déjà dans le CSV. Si Colab coupe, relancer la cellule, rien n'est perdu ;
   - vérification : 108 lignes et tableau des AUC moyennes à 128 px.
5. Télécharger `sy19-p4/reports/metrics/p4_invest_resolution.csv` (clic droit > Télécharger) et le copier dans `sy19-p4/reports/metrics/` sur le Mac, à la place de l'ancien.
6. Me prévenir : je régénère la figure 3, rédige la section « Investigation 1 » et rends le HTML et le PDF.

## À savoir
- Les 19 nouvelles lignes viennent de CUDA et non de MPS : les AUC du CNN ne seront pas identiques au bit près à un run sur Mac. C'est sans effet sur les conclusions, mais à mentionner en une phrase dans le notebook.
- Colab gratuit peut couper après une période d'inactivité ou ~12 h. Télécharger le CSV de temps en temps.
- Sur le Mac, `sy19-p4/colab/zi9uF2zI` est un fichier temporaire laissé par la création du zip : tu peux le supprimer.
