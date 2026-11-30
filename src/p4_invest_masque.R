# Projet 4, étape 13 : investigation 2. Les modèles regardent-ils les poumons ?
# (A) Réapprentissage sur images masquées : on remplace soit la périphérie (bande de 20 % du côté), soit le
#     centre (carré central de 60 %), par l'image moyenne du train. Si un modèle qui ne voit QUE la périphérie
#     reste bon, la base contient un signal hors poumons (cadrage, collimation, marqueurs, morphologie).
#     La périphérie contient encore le bord externe des poumons : deux variantes plus strictes ne gardent que
#     les quatre coins (carrés de 15 % du côté) ou la bande du haut (12 % : cou, épaules), sans tissu pulmonaire.
# (B) Masquage au moment du test seulement, sur le CNN principal (sensibilité à chaque zone).
# (C) Carte de saillance du CNN principal : |d logit / d pixel| moyen sur le test, part dans le centre.
# Rscript src/p4_invest_masque.R
suppressMessages(library(e1071))
source("src/p4_eval.R"); source("src/p4_nn.R")
d <- load_p4(P4_MAIN_RES); r <- P4_MAIN_RES; tr <- d$split == "train"
hp <- function(f) read.csv(file.path("reports/metrics/p4_models", f))[1, ]
svm_hp <- hp("svm_rbf.csv"); cnn_hp <- hp("cnn.csv")

# Masques (vecteurs logiques sur les pixels, ordre ligne par ligne)
b <- round(0.2 * r); ij <- expand.grid(col = 1:r, row = 1:r)          # col varie le plus vite = ordre C
centre <- ij$row > b & ij$row <= r - b & ij$col > b & ij$col <= r - b
cc <- round(0.15 * r); coins <- (ij$row <= cc | ij$row > r - cc) & (ij$col <= cc | ij$col > r - cc)
haut <- ij$row <= round(0.12 * r)
mu <- colMeans(d$X[tr, ])
masque <- function(X, zone) { X[, zone] <- rep(mu[zone], each = nrow(X)); X }
variantes <- list(complete = function(X) X, centre_seul = function(X) masque(X, !centre),
                  peripherie_seule = function(X) masque(X, centre), coins_seuls = function(X) masque(X, !coins),
                  haut_seul = function(X) masque(X, !haut))
saveRDS(list(centre = centre, coins = coins, haut = haut), "reports/preds/p4_masques.rds")

fit_svm <- function(Xa, ya, Xb) {
  k <- svm_hp$k; pc <- p4_pca(Xa, k); s <- apply(pc$train, 2, sd)
  m <- svm(scale(pc$train, FALSE, s), factor(ya, 0:1), kernel = "radial", cost = svm_hp$C, gamma = svm_hp$gamma_relatif / k, scale = FALSE)
  lapply(Xb, function(X) { dv <- attr(predict(m, scale(pc$proj(X), FALSE, s), decision.values = TRUE), "decision.values")
                           if (colnames(dv) == "0/1") -dv[, 1] else dv[, 1] })
}
fit_cnn <- function(Xa, ya, Xb, seed) {
  ho <- p4_holdout(ya); fi <- setdiff(seq_along(ya), ho)
  m <- p4_nn_train(Xa[fi, ], ya[fi], cnn = TRUE, epochs = 30, dropout = cnn_hp$dropout, wd = cnn_hp$wd, shift = cnn_hp$shift,
                   X_hold = Xa[ho, ], y_hold = ya[ho], keep_best = TRUE, seed = seed)
  lapply(Xb, function(X) p4_nn_predict(m$net, X, TRUE))
}

# (A) résultats ajoutés variante par variante (reprise possible)
yv <- d$y[d$split == "val"]; yt <- d$y[d$split == "test"]
OUT_A <- "reports/metrics/p4_invest_masque_reapprentissage.csv"
deja <- if (file.exists(OUT_A)) unique(read.csv(OUT_A)$variante) else character(0)
for (v in setdiff(names(variantes), deja)) {
  X <- variantes[[v]](d$X); Xa <- X[tr, ]; ya <- d$y[tr]; Xb <- list(X[d$split == "val", ], X[d$split == "test", ])
  runs <- c(list(list(modele = "svm_rbf", tirage = 1, p = fit_svm(Xa, ya, Xb))),
            lapply(1:3, function(s) list(modele = "cnn", tirage = s, p = fit_cnn(Xa, ya, Xb, seed = 18 + s))))
  out <- do.call(rbind, lapply(runs, function(u) data.frame(variante = v, modele = u$modele, tirage = u$tirage,
                                                            auc_val = p4_auc(yv, u$p[[1]]), auc_test = p4_auc(yt, u$p[[2]]))))
  print(out, digits = 4)
  write.table(out, OUT_A, sep = ",", append = file.exists(OUT_A), col.names = !file.exists(OUT_A), row.names = FALSE)
}

# (B) CNN principal, masquage au test seulement
net <- torch_load("reports/preds/p4_cnn.pt")$to(device = P4_DEVICE)
resB <- do.call(rbind, lapply(names(variantes), function(v) {
  X <- variantes[[v]](d$X)
  data.frame(variante = v, auc_val = p4_auc(yv, p4_nn_predict(net, X[d$split == "val", ], TRUE)),
             auc_test = p4_auc(yt, p4_nn_predict(net, X[d$split == "test", ], TRUE)))
}))
print(resB, digits = 4)
write.csv(resB, "reports/metrics/p4_invest_masque_test.csv", row.names = FALSE)

# (C) Saillance : gradient du logit par rapport aux pixels, en valeur absolue, moyenné par classe (test)
Xt <- d$X[d$split == "test", ]; net$eval()
grads <- do.call(rbind, lapply(split(seq_len(nrow(Xt)), ceiling(seq_len(nrow(Xt)) / 128)), function(i) {
  x <- p4_tensor(Xt[i, , drop = FALSE], TRUE)$to(device = P4_DEVICE)$requires_grad_(TRUE)
  net(x)$sum()$backward()
  as.matrix(x$grad$abs()$view(c(length(i), -1))$cpu())
}))
sal <- rbind(normal = colMeans(grads[yt == 0, ]), pneumonie = colMeans(grads[yt == 1, ]))
saveRDS(sal, "reports/preds/p4_saillance.rds")
part <- data.frame(classe = rownames(sal), part_saillance_centre = rowSums(sal[, centre]) / rowSums(sal),
                   part_surface_centre = mean(centre))
print(part); write.csv(part, "reports/metrics/p4_invest_saillance.csv", row.names = FALSE)
png("reports/figures/p4_saillance.png", width = 1050, height = 360)
par(mfrow = c(1, 3), mar = c(0.3, 0.3, 1.6, 0.3))
p4_show(mu, main = "image moyenne et zone centrale"); rect(b / r, b / r, 1 - b / r, 1 - b / r, border = "gold", lwd = 2)
for (k in rownames(sal)) { s <- p4_img(sal[k, ]); image(t(s)[, nrow(s):1], col = hcl.colors(100, "inferno"), axes = FALSE, asp = 1,
                                                         main = paste("saillance du CNN,", k)) }
dev.off()
