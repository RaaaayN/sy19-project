# PROGRESS : projet 4, détection de pneumonie (PneumoniaMNIST)

- [x] 1. Données : lecture des `.npz` en R pur, trois résolutions, découpage officiel, test
- [x] 2. Exploration : classes par split, images types, image moyenne par classe, ACP
- [x] 3. Protocole commun : CV stratifiée 5 plis sur le train, seuil choisi sur la validation, test touché une fois ; AUC (IC DeLong), sensibilité, spécificité, exactitude équilibrée
- [x] 4. Baselines : classe majoritaire, intensité moyenne de l'image
- [x] 5. Logistique pénalisée (ridge, lasso) sur les pixels, carte des coefficients
- [x] 6. ACP + LDA, ACP + QDA
- [x] 7. ACP + SVM RBF (k, C, gamma par CV)
- [x] 8. Random forest sur les pixels (mtry, taille des feuilles par OOB)
- [x] 9. MLP (torch) sur les pixels
- [x] 10. CNN (torch) : dropout, weight decay, early stopping sur la validation
- [x] 11. Comparaison des modèles (ROC, DeLong, confusion) et décalage validation/test
- [x] 12. Investigation 1 : résolution (28, 64, 128) x taille d'apprentissage (10 % à 100 %)
- [x] 13. Investigation 2 : le modèle regarde-t-il les poumons ? (masquage centre/bords, cartes de saillance)
- [x] 14. Notebook reports/projet.Rmd rendu en HTML, rapport PDF 6 pages, rapport.md
- [ ] 15. Archive zip du rendu, pull request vers main
