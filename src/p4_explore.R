# Projet 4, étape 2 : exploration. Rscript src/p4_explore.R
source("src/p4_eval.R")
dir.create("reports/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("reports/metrics", recursive = TRUE, showWarnings = FALSE)
d <- load_p4(P4_MAIN_RES); tr <- d$split == "train"

cl <- as.data.frame.matrix(table(d$split, d$y)); names(cl) <- c("normal", "pneumonie")
cl$split <- rownames(cl); cl$n <- cl$normal + cl$pneumonie; cl$taux_pneumonie <- cl$pneumonie / cl$n
write.csv(cl[, c("split", "n", "normal", "pneumonie", "taux_pneumonie")], "reports/metrics/p4_classes.csv", row.names = FALSE)
print(cl)

# Exemples d'images (128 px pour la lisibilité)
h <- load_p4(128); set.seed(P4_SEED)
ex <- c(sample(which(h$y == 0 & h$split == "train"), 4), sample(which(h$y == 1 & h$split == "train"), 4))
png("reports/figures/p4_exemples.png", width = 1200, height = 330)
par(mfrow = c(2, 4), mar = c(0.3, 0.3, 1.6, 0.3))
for (i in ex) p4_show(h$X[i, ], main = c("normal", "pneumonie")[h$y[i] + 1])
dev.off()

# Image moyenne par classe et différence : où les classes diffèrent-elles en moyenne ?
m0 <- colMeans(d$X[tr & d$y == 0, ]); m1 <- colMeans(d$X[tr & d$y == 1, ])
png("reports/figures/p4_moyennes.png", width = 1050, height = 360)
par(mfrow = c(1, 3), mar = c(0.3, 0.3, 1.6, 0.3))
p4_show(m0, main = "moyenne normal"); p4_show(m1, main = "moyenne pneumonie")
dd <- p4_img(m1 - m0); z <- max(abs(dd))
image(t(dd)[, nrow(dd):1], col = hcl.colors(101, "Blue-Red 3"), zlim = c(-z, z), axes = FALSE, asp = 1,
      main = "pneumonie - normal")
dev.off()

# Statistiques globales simples : intensité moyenne et contraste par classe
st <- data.frame(classe = c("normal", "pneumonie")[d$y[tr] + 1], intensite = rowMeans(d$X[tr, ]),
                 contraste = apply(d$X[tr, ], 1, sd))
write.csv(aggregate(cbind(intensite, contraste) ~ classe, st, mean), "reports/metrics/p4_stats_classes.csv", row.names = FALSE)

# ACP sur le train : variance expliquée et deux premières composantes
pc <- p4_pca(d$X[tr, ], 200)
tot <- sum(apply(d$X[tr, ], 2, var)); ve <- pc$sdev^2 / tot
write.csv(data.frame(k = 1:200, variance_cumulee = cumsum(ve)), "reports/metrics/p4_acp_variance.csv", row.names = FALSE)
cat("variance cumulée k = 10, 50, 100, 200 :", round(cumsum(ve)[c(10, 50, 100, 200)], 3), "\n")
png("reports/figures/p4_acp.png", width = 1100, height = 420)
par(mfrow = c(1, 2))
plot(cumsum(ve), type = "l", lwd = 2, xlab = "nombre de composantes", ylab = "variance expliquée cumulée", ylim = c(0, 1))
abline(v = c(20, 50, 100), lty = 3, col = "grey50")
plot(pc$train[, 1:2], col = adjustcolor(c("steelblue", "firebrick")[d$y[tr] + 1], 0.35), pch = 16, cex = 0.6,
     xlab = "CP1", ylab = "CP2"); legend("topright", c("normal", "pneumonie"), col = c("steelblue", "firebrick"), pch = 16)
dev.off()
png("reports/figures/p4_acp_composantes.png", width = 1200, height = 260)
par(mfrow = c(1, 6), mar = c(0.3, 0.3, 1.6, 0.3))
for (j in 1:6) { v <- p4_img(pc$v[, j]); image(t(v)[, nrow(v):1], col = hcl.colors(101, "Blue-Red 3"), axes = FALSE, asp = 1, main = paste0("CP", j)) }
dev.off()
