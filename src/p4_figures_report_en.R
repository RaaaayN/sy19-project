# Project 4: figures of the English PDF report (reports/figures/report_en/). Rscript src/p4_figures_report_en.R
# English copy of src/p4_figures_rapport.R (same data and layout, translated labels).
# Lit uniquement les sorties des étapes précédentes (metrics, preds) : aucun réentraînement.
suppressMessages({ library(ggplot2); library(patchwork) })
source("src/p4_data.R")
OUT <- "reports/figures/report_en"; dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
m <- function(f) read.csv(file.path("reports/metrics", f))
th <- theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank(), legend.position = "bottom",
                                            plot.title = element_text(face = "bold", size = 10))
LAB <- c(majoritaire = "Majority class", intensite_contraste = "Intensity + contrast", ridge = "Ridge logistic",
         lasso = "Lasso logistic", lda = "PCA + LDA", qda = "PCA + QDA", svm_rbf = "PCA + RBF SVM",
         random_forest = "Random forest", mlp = "MLP", cnn = "CNN")
COL <- c(svm_rbf = "#e66101", random_forest = "#1b9e77", cnn = "#d7191c")
heat <- function(v, pal, main, sym = TRUE) {
  s <- p4_img(v); z <- if (sym) c(-1, 1) * max(abs(s)) else range(s)
  image(t(s)[, nrow(s):1], col = pal, zlim = z, axes = FALSE, asp = 1, main = main, useRaster = TRUE)
}

# Figure 1 : exemples (128 px) et différence des images moyennes (64 px)
h <- load_p4(128); d <- load_p4(64); tr <- d$split == "train"
set.seed(7); ex <- c(sample(which(h$y == 0 & h$split == "train"), 2), sample(which(h$y == 1 & h$split == "train"), 2))
png(file.path(OUT, "fig1_data.png"), width = 2100, height = 400, res = 200)
par(mfrow = c(1, 6), mar = c(0.2, 0.2, 1.4, 0.2), cex.main = 0.85)
for (i in ex) p4_show(h$X[i, ], main = c("normal", "pneumonia")[h$y[i] + 1])
p4_show(colMeans(d$X[tr & d$y == 1, ]), main = "mean pneumonia")
heat(colMeans(d$X[tr & d$y == 1, ]) - colMeans(d$X[tr & d$y == 0, ]), hcl.colors(101, "Blue-Red 3"), "pneumonia - normal")
dev.off()

# Figure 2 : (a) AUC validation et test avec IC DeLong ; (b) scores du CNN sur les radios normales, val vs test
cmp <- m("p4_comparaison.csv"); cmp <- cmp[cmp$modele != "majoritaire", ]
cmp$lab <- factor(LAB[cmp$modele], rev(LAB[cmp$modele]))
long <- rbind(data.frame(lab = cmp$lab, jeu = "validation", auc = cmp$auc_val, lo = NA, hi = NA),
              data.frame(lab = cmp$lab, jeu = "test", auc = cmp$auc_test, lo = cmp$auc_bas, hi = cmp$auc_haut))
pa <- ggplot(long, aes(auc, lab, colour = jeu)) + geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, orientation = "y", na.rm = TRUE) +
  geom_point(size = 2) + scale_colour_manual(values = c(validation = "grey55", test = "black"), name = NULL) +
  labs(x = "AUC", y = NULL, title = "(a) Validation vs official test") + th
cnn <- readRDS("reports/preds/p4_cnn.rds"); thr <- cmp$seuil[cmp$modele == "cnn"]
sc <- rbind(data.frame(jeu = "validation", classe = cnn$val$y, p = cnn$val$p), data.frame(jeu = "test", classe = cnn$test$y, p = cnn$test$p))
sc$classe <- factor(c("normal", "pneumonia")[sc$classe + 1]); sc$jeu <- factor(sc$jeu, c("validation", "test"))
pb <- ggplot(sc, aes(pmin(pmax(p, 1e-4), 1 - 1e-4), fill = classe)) +
  geom_histogram(bins = 30, position = "identity", alpha = 0.6) + facet_wrap(~jeu, ncol = 1, scales = "free_y") +
  geom_vline(xintercept = thr, linetype = 2) + scale_x_continuous(trans = "logit", breaks = c(0.001, 0.01, 0.1, 0.5, 0.9, 0.99)) +
  scale_fill_manual(values = c(normal = "steelblue", pneumonia = "firebrick"), name = NULL) +
  labs(x = "predicted probability (logit scale)", y = "images", title = "(b) CNN scores and threshold\nchosen on validation") + th
ggsave(file.path(OUT, "fig2_comparison.png"), pa + pb + plot_layout(widths = c(1, 1.15)), width = 7.4, height = 3.3, dpi = 220)

# Figure 3 : investigation 1, AUC test selon la taille d'apprentissage et la résolution
if (file.exists("reports/metrics/p4_invest_resolution.csv")) {
  r <- m("p4_invest_resolution.csv")
  ag <- aggregate(cbind(auc_test, auc_val) ~ modele + res + frac + n_train, r, mean)
  ag$lo <- aggregate(auc_test ~ modele + res + frac + n_train, r, min)$auc_test
  ag$hi <- aggregate(auc_test ~ modele + res + frac + n_train, r, max)$auc_test
  ag$res <- factor(paste(ag$res, "px"), paste(P4_RES, "px")); ag$lab <- LAB[ag$modele]
  p3 <- ggplot(ag, aes(n_train, auc_test, colour = lab)) + geom_ribbon(aes(ymin = lo, ymax = hi, fill = lab), alpha = 0.15, colour = NA) +
    geom_line() + geom_point(size = 1.4) + facet_wrap(~res) + scale_x_log10(breaks = c(470, 1177, 2354, 4708)) +
    scale_colour_manual(values = setNames(COL, LAB[names(COL)]), name = NULL) + scale_fill_manual(values = setNames(COL, LAB[names(COL)]), guide = "none") +
    labs(x = "training images (log scale)", y = "test AUC", title = "Test AUC: mean and range over 3 subsamples") + th
  ggsave(file.path(OUT, "fig3_resolution.png"), p3, width = 7.4, height = 2.9, dpi = 220)
}

# Figure 4 : investigation 2, (a) cartes (ridge, forêt, saillance CNN) ; (b) AUC selon la zone visible
if (file.exists("reports/metrics/p4_invest_masque_reapprentissage.csv")) {
  sal <- readRDS("reports/preds/p4_saillance.rds")
  png(file.path(OUT, "fig4a_maps.png"), width = 1800, height = 480, res = 200)
  par(mfrow = c(1, 4), mar = c(0.2, 0.2, 1.4, 0.2), cex.main = 0.8)
  # zones de l'investigation : centre (jaune), coins (cyan), bande du haut (magenta)
  p4_show(colMeans(d$X[tr, ]), main = "masked regions"); b <- 0.2; cc <- 0.15; hh <- 0.12
  rect(b, b, 1 - b, 1 - b, border = "gold", lwd = 2)
  for (x0 in c(0, 1 - cc)) for (y0 in c(0, 1 - cc)) rect(x0, y0, x0 + cc, y0 + cc, border = "cyan", lwd = 2)
  rect(0.01, 1 - hh, 0.99, 0.99, border = "magenta", lwd = 2, lty = 2)
  heat(readRDS("reports/preds/p4_ridge_coefs.rds"), hcl.colors(101, "Blue-Red 3"), "ridge coefficients")
  heat(readRDS("reports/preds/p4_rf_importance.rds"), hcl.colors(100, "YlOrRd", rev = TRUE), "forest importance", sym = FALSE)
  heat(colMeans(sal), hcl.colors(100, "inferno"), "CNN saliency (test)", sym = FALSE)
  dev.off()
  ra <- m("p4_invest_masque_reapprentissage.csv")
  ag <- aggregate(cbind(auc_val, auc_test) ~ variante + modele, ra, mean)
  ag <- rbind(data.frame(ag[, 1:2], jeu = "validation", auc = ag$auc_val), data.frame(ag[, 1:2], jeu = "test", auc = ag$auc_test))
  VAR <- c(complete = "full\nimage", centre_seul = "centre\nonly", peripherie_seule = "periphery\nonly",
           coins_seuls = "4 corners\nonly", haut_seul = "top strip\nonly")
  ag$variante <- factor(VAR[ag$variante], VAR)
  ag$jeu <- factor(ag$jeu, c("validation", "test")); ag$lab <- LAB[ag$modele]
  p4 <- ggplot(ag, aes(variante, auc, fill = jeu)) + geom_col(position = position_dodge(0.75), width = 0.7) +
    geom_text(aes(label = sprintf("%.3f", auc)), position = position_dodge(0.75), vjust = -0.3, size = 2.6) +
    facet_wrap(~lab) + coord_cartesian(ylim = c(0.5, 1.02)) + scale_fill_manual(values = c(validation = "grey70", test = "grey25"), name = NULL) +
    labs(x = "region visible at training and test time", y = "AUC", title = "Retraining on masked images") + th
  ggsave(file.path(OUT, "fig4b_masking.png"), p4, width = 7.4, height = 2.6, dpi = 220)
}
