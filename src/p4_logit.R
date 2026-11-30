# Projet 4, étape 5 : régression logistique pénalisée sur les 4 096 pixels (glmnet).
# Ridge (alpha = 0) et lasso (alpha = 1) ; lambda par CV stratifiée 5 plis (AUC), règle 1-SE.
# Rscript src/p4_logit.R
suppressMessages(library(glmnet))
source("src/p4_eval.R")
d <- load_p4(P4_MAIN_RES); tr <- d$split == "train"; va <- d$split == "val"; te <- d$split == "test"
folds <- p4_folds(d$y[tr])
res <- list()
for (a in c(ridge = 0, lasso = 1)) {
  name <- names(which(c(ridge = 0, lasso = 1) == a))
  set.seed(P4_SEED)
  cv <- cv.glmnet(d$X[tr, ], d$y[tr], family = "binomial", alpha = a, foldid = folds, type.measure = "auc")
  i <- which(cv$lambda == cv$lambda.1se)
  cat(name, ": lambda.1se =", signif(cv$lambda.1se, 3), " AUC CV =", round(cv$cvm[i], 4),
      " coefficients non nuls =", cv$nzero[i], "\n")
  res[[name]] <- data.frame(modele = name, lambda = cv$lambda.1se, auc_cv = cv$cvm[i], non_nuls = cv$nzero[i])
  pr <- function(m) as.numeric(predict(cv, d$X[m, ], s = "lambda.1se", type = "response"))
  p4_save(name, d, pr(va), pr(te), extra = list(lambda = cv$lambda.1se, auc_cv = cv$cvm[i]))
  png(sprintf("reports/figures/p4_%s_cv.png", name), width = 600, height = 420); plot(cv); dev.off()
  saveRDS(as.numeric(coef(cv, s = "lambda.1se"))[-1], sprintf("reports/preds/p4_%s_coefs.rds", name))
}
write.csv(do.call(rbind, res), "reports/metrics/p4_logit_selection.csv", row.names = FALSE)

# Cartes des coefficients : quels pixels poussent vers « pneumonie » (rouge) ou « normal » (bleu) ?
png("reports/figures/p4_logit_coefs.png", width = 800, height = 400)
par(mfrow = c(1, 2), mar = c(0.3, 0.3, 1.6, 0.3))
for (name in c("ridge", "lasso")) {
  b <- p4_img(readRDS(sprintf("reports/preds/p4_%s_coefs.rds", name))); z <- max(abs(b))
  image(t(b)[, nrow(b):1], col = hcl.colors(101, "Blue-Red 3"), zlim = c(-z, z), axes = FALSE, asp = 1, main = name)
}
dev.off()
