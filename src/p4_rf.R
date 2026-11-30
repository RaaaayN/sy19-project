# Projet 4, étape 8 : random forest sur les 4 096 pixels (ranger). Rscript src/p4_rf.R
# mtry et taille minimale des feuilles choisis par l'AUC out-of-bag sur le train (500 arbres).
suppressMessages(library(ranger))
source("src/p4_eval.R")
d <- load_p4(P4_MAIN_RES); tr <- d$split == "train"
df <- function(m) { x <- as.data.frame(d$X[m, ]); names(x) <- paste0("px", seq_len(ncol(x))); x }
Xtr <- df(tr); ytr <- factor(d$y[tr], 0:1)
grid <- expand.grid(mtry = c(16, 64, 256, 1024), min_node = c(1, 10, 50))
grid$auc_oob <- sapply(seq_len(nrow(grid)), function(i) {
  m <- ranger(x = Xtr, y = ytr, num.trees = 500, mtry = grid$mtry[i], min.node.size = grid$min_node[i],
              probability = TRUE, seed = P4_SEED, num.threads = 8)
  a <- p4_auc(d$y[tr], m$predictions[, "1"]); cat(sprintf("mtry=%4d min_node=%2d AUC OOB=%.4f\n", grid$mtry[i], grid$min_node[i], a)); a
})
write.csv(grid, "reports/metrics/p4_rf_grille.csv", row.names = FALSE)
b <- grid[which.max(grid$auc_oob), ]
m <- ranger(x = Xtr, y = ytr, num.trees = 1000, mtry = b$mtry, min.node.size = b$min_node, probability = TRUE,
            importance = "impurity", seed = P4_SEED, num.threads = 8)
pr <- function(s) predict(m, df(d$split == s))$predictions[, "1"]
p4_save("random_forest", d, pr("val"), pr("test"), extra = list(mtry = b$mtry, min_node = b$min_node, auc_oob = b$auc_oob))
saveRDS(m$variable.importance, "reports/preds/p4_rf_importance.rds")
png("reports/figures/p4_rf_importance.png", width = 450, height = 450); par(mar = c(0.3, 0.3, 1.6, 0.3))
im <- p4_img(m$variable.importance); image(t(im)[, nrow(im):1], col = hcl.colors(100, "YlOrRd", rev = TRUE), axes = FALSE, asp = 1,
                                          main = "importance des pixels (impureté de Gini)")
dev.off()
