# Projet 4, étape 11 : comparaison des modèles et décalage validation -> test. Rscript src/p4_compare.R
source("src/p4_eval.R")
ORDRE <- c("majoritaire", "intensite_contraste", "ridge", "lasso", "lda", "qda", "svm_rbf", "random_forest", "mlp", "cnn")
cmp <- do.call(rbind, lapply(ORDRE, function(m) read.csv(sprintf("reports/metrics/p4_models/%s.csv", m))[, 1:15]))
wide <- merge(cmp[cmp$jeu == "val", c("modele", "auc", "exactitude_equilibree")],
              cmp[cmp$jeu == "test", c("modele", "auc", "auc_bas", "auc_haut", "sensibilite", "specificite", "exactitude_equilibree", "seuil")],
              by = "modele", suffixes = c("_val", "_test"))
wide <- wide[match(ORDRE, wide$modele), ]
pr <- lapply(setNames(ORDRE, ORDRE), function(m) readRDS(sprintf("reports/preds/p4_%s.rds", m)))

# Seuil « oracle » (Youden sur le test lui-même) : ce que l'on perd à cause du seuil, pas du classement.
wide$exactitude_equilibree_oracle <- sapply(wide$modele, function(m) {
  t <- pr[[m]]$test; p4_metrics(t$y, t$p, p4_youden(t$y, t$p))$exactitude_equilibree })
# Test de DeLong apparié contre le meilleur modèle en validation (pas en test : le test ne sert pas à choisir)
best <- wide$modele[which.max(ifelse(wide$modele == "majoritaire", -Inf, wide$auc_val))]
roc_t <- function(m) roc(pr[[m]]$test$y, pr[[m]]$test$p, quiet = TRUE, direction = "<", levels = 0:1)
wide$p_delong_vs_meilleur <- sapply(wide$modele, function(m)
  if (m %in% c(best, "majoritaire")) NA else roc.test(roc_t(best), roc_t(m), method = "delong", paired = TRUE)$p.value)
cat("meilleur modèle en validation :", best, "\n"); print(wide, digits = 3)
write.csv(wide, "reports/metrics/p4_comparaison.csv", row.names = FALSE)

# Confusion sur le test pour les modèles principaux
conf <- do.call(rbind, lapply(c("lasso", "svm_rbf", "random_forest", "cnn"), function(m)
  cmp[cmp$modele == m & cmp$jeu == "test", c("modele", "tp", "fp", "fn", "tn")]))
write.csv(conf, "reports/metrics/p4_confusion_test.csv", row.names = FALSE)

# Courbes ROC sur le test
cols <- c(ridge = "grey60", lasso = "#7b3294", lda = "#a6611a", svm_rbf = "#e66101", random_forest = "#1b9e77", mlp = "#2c7bb6", cnn = "#d7191c")
png("reports/figures/p4_roc_test.png", width = 600, height = 560)
plot(roc_t("cnn"), col = cols["cnn"], lwd = 2, legacy.axes = TRUE, main = "ROC sur le test (624 images)")
for (m in setdiff(names(cols), "cnn")) plot(roc_t(m), col = cols[m], lwd = 1.5, add = TRUE)
legend("bottomright", sprintf("%s (AUC %.3f)", names(cols), sapply(names(cols), function(m) wide$auc_test[wide$modele == m])),
       col = cols, lwd = 2, cex = 0.85)
dev.off()

# Décalage : distribution des scores du CNN par classe, validation contre test. Si les normaux du test ont des
# scores plus élevés que ceux de la validation, le seuil choisi en validation produit des faux positifs.
dist <- do.call(rbind, lapply(c("val", "test"), function(j) data.frame(jeu = j, classe = c("normal", "pneumonie")[pr$cnn[[j]]$y + 1], p = pr$cnn[[j]]$p)))
q <- aggregate(p ~ jeu + classe, dist, function(x) c(mediane = median(x), part_sup_seuil = mean(x >= wide$seuil[wide$modele == "cnn"])))
q <- do.call(data.frame, q); print(q, digits = 3)
write.csv(q, "reports/metrics/p4_decalage_scores.csv", row.names = FALSE)
