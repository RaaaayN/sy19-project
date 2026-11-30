# Projet 4, étape 6 : ACP + analyse discriminante (LDA, QDA). Rscript src/p4_da.R
# Le nombre de composantes k est choisi par CV stratifiée 5 plis (ACP réajustée dans chaque pli).
suppressMessages(library(MASS))
source("src/p4_eval.R")
d <- load_p4(P4_MAIN_RES); tr <- d$split == "train"
Xtr <- d$X[tr, ]; ytr <- d$y[tr]; folds <- p4_folds(ytr)
da_fit <- function(method, k) function(Xa, ya, Xb) {
  pc <- p4_pca(Xa, k); m <- method(pc$train, factor(ya))
  predict(m, pc$proj(Xb))$posterior[, "1"]
}
grid <- rbind(data.frame(modele = "lda", k = c(5, 10, 20, 50, 100, 200)),
              data.frame(modele = "qda", k = c(5, 10, 20, 50, 100)))
grid$auc_cv <- mapply(function(m, k) p4_cv_auc(Xtr, ytr, da_fit(if (m == "lda") lda else qda, k), folds),
                      grid$modele, grid$k)
print(grid); write.csv(grid, "reports/metrics/p4_da_grille.csv", row.names = FALSE)
for (m in c("lda", "qda")) {
  g <- grid[grid$modele == m, ]; k <- g$k[which.max(g$auc_cv)]
  f <- da_fit(if (m == "lda") lda else qda, k)
  p4_save(m, d, f(Xtr, ytr, d$X[d$split == "val", ]), f(Xtr, ytr, d$X[d$split == "test", ]),
          extra = list(k = k, auc_cv = max(g$auc_cv)))
}
