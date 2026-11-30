# Projet 4, étape 10 : réseau convolutif (torch, GPU MPS si disponible). Rscript src/p4_cnn.R
# Contrôle de la complexité (cours 13) : dropout, weight decay, augmentation par translation, early stopping.
# Hyperparamètres et nombre d'époques sur un hold-out stratifié de 20 % du train ; réajustement sur tout le train.
source("src/p4_eval.R"); source("src/p4_nn.R")
d <- load_p4(P4_MAIN_RES); itr <- which(d$split == "train"); X <- d$X; y <- d$y
ho <- itr[p4_holdout(y[itr])]; fi <- setdiff(itr, ho)
grid <- expand.grid(dropout = c(0, 0.5), wd = c(0, 1e-3), shift = c(0, 4))
t0 <- Sys.time()
hists <- lapply(seq_len(nrow(grid)), function(i) {
  r <- p4_nn_train(X[fi, ], y[fi], cnn = TRUE, epochs = 30, dropout = grid$dropout[i], wd = grid$wd[i],
                   shift = grid$shift[i], X_hold = X[ho, ], y_hold = y[ho])
  cat(sprintf("dropout=%.1f wd=%g shift=%d  AUC hold-out max=%.4f (époque %d)  [%s]\n", grid$dropout[i], grid$wd[i],
              grid$shift[i], max(r$hist), which.max(r$hist), format(Sys.time() - t0))); r$hist
})
grid$auc_holdout <- sapply(hists, max); grid$epoques <- sapply(hists, which.max)
write.csv(grid, "reports/metrics/p4_cnn_grille.csv", row.names = FALSE)
saveRDS(hists, "reports/preds/p4_cnn_courbes.rds")
b <- grid[which.max(grid$auc_holdout), ]
fin <- p4_nn_train(X[itr, ], y[itr], cnn = TRUE, epochs = b$epoques, dropout = b$dropout, wd = b$wd, shift = b$shift)
torch_save(fin$net, "reports/preds/p4_cnn.pt")
p4_save("cnn", d, p4_nn_predict(fin$net, X[d$split == "val", ], TRUE), p4_nn_predict(fin$net, X[d$split == "test", ], TRUE),
        extra = list(dropout = b$dropout, wd = b$wd, shift = b$shift, epoques = b$epoques, auc_holdout = b$auc_holdout))
