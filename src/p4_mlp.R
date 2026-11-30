# Projet 4, étape 9 : perceptron multicouche sur les 4 096 pixels (torch). Rscript src/p4_mlp.R
# Taille cachée, dropout, weight decay et nombre d'époques choisis sur un hold-out stratifié de 20 % du train ;
# réajustement final sur tout le train avec le nombre d'époques retenu.
source("src/p4_eval.R"); source("src/p4_nn.R")
d <- load_p4(P4_MAIN_RES); itr <- which(d$split == "train"); X <- d$X; y <- d$y
ho <- itr[p4_holdout(y[itr])]; fi <- setdiff(itr, ho)
grid <- expand.grid(h = c(64, 256), dropout = c(0, 0.5), wd = c(0, 1e-3))
hists <- lapply(seq_len(nrow(grid)), function(i) {
  r <- p4_nn_train(X[fi, ], y[fi], cnn = FALSE, epochs = 60, h = grid$h[i], dropout = grid$dropout[i], wd = grid$wd[i],
                   X_hold = X[ho, ], y_hold = y[ho])
  cat(sprintf("h=%3d dropout=%.1f wd=%g  AUC hold-out max=%.4f (époque %d)\n", grid$h[i], grid$dropout[i], grid$wd[i],
              max(r$hist), which.max(r$hist))); r$hist
})
grid$auc_holdout <- sapply(hists, max); grid$epoques <- sapply(hists, which.max)
write.csv(grid, "reports/metrics/p4_mlp_grille.csv", row.names = FALSE)
saveRDS(hists, "reports/preds/p4_mlp_courbes.rds")
b <- grid[which.max(grid$auc_holdout), ]
fin <- p4_nn_train(X[itr, ], y[itr], cnn = FALSE, epochs = b$epoques, h = b$h, dropout = b$dropout, wd = b$wd)
p4_save("mlp", d, p4_nn_predict(fin$net, X[d$split == "val", ], FALSE), p4_nn_predict(fin$net, X[d$split == "test", ], FALSE),
        extra = list(h = b$h, dropout = b$dropout, wd = b$wd, epoques = b$epoques, auc_holdout = b$auc_holdout))
