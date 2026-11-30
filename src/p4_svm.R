# Projet 4, étape 7 : ACP + SVM à noyau RBF (e1071). Rscript src/p4_svm.R
# Grille (k composantes, C, gamma) par CV stratifiée 5 plis ; ACP et standardisation réajustées par pli.
# Score = valeur de décision du SVM (suffit pour l'AUC ; le seuil est choisi sur la validation).
suppressMessages(library(e1071))
source("src/p4_eval.R")
d <- load_p4(P4_MAIN_RES); tr <- d$split == "train"
Xtr <- d$X[tr, ]; ytr <- d$y[tr]; folds <- p4_folds(ytr)
svm_fit <- function(k, C, gamma) function(Xa, ya, Xb) {
  pc <- p4_pca(Xa, k); s <- apply(pc$train, 2, sd)
  m <- svm(scale(pc$train, FALSE, s), factor(ya, 0:1), kernel = "radial", cost = C, gamma = gamma / k, scale = FALSE)
  dv <- attr(predict(m, scale(pc$proj(Xb), FALSE, s), decision.values = TRUE), "decision.values")
  if (colnames(dv) == "0/1") -dv[, 1] else dv[, 1]     # orienté vers la classe 1 (pneumonie)
}
grid <- expand.grid(k = c(20, 50, 100), C = c(1, 10, 100), gamma = c(0.25, 1, 4))   # gamma relatif : gamma/k
t0 <- Sys.time()
grid$auc_cv <- sapply(seq_len(nrow(grid)), function(i) {
  a <- p4_cv_auc(Xtr, ytr, svm_fit(grid$k[i], grid$C[i], grid$gamma[i]), folds)
  cat(sprintf("k=%3d C=%5g gamma=%4g/k  AUC CV=%.4f\n", grid$k[i], grid$C[i], grid$gamma[i], a)); a
})
cat("durée :", format(Sys.time() - t0), "\n")
write.csv(grid, "reports/metrics/p4_svm_grille.csv", row.names = FALSE)
b <- grid[which.max(grid$auc_cv), ]; f <- svm_fit(b$k, b$C, b$gamma)
p4_save("svm_rbf", d, f(Xtr, ytr, d$X[d$split == "val", ]), f(Xtr, ytr, d$X[d$split == "test", ]),
        extra = list(k = b$k, C = b$C, gamma_relatif = b$gamma, auc_cv = b$auc_cv))
