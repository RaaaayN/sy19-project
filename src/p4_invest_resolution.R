# Projet 4, étape 12 : investigation 1. De quelle résolution et de combien d'images a-t-on besoin ?
# Plan factoriel : résolution {28, 64, 128} x fraction du train {10, 25, 50, 100 %} x 3 tirages stratifiés,
# pour trois familles : ACP + SVM RBF, random forest, CNN. Hyperparamètres fixés à ceux retenus à 64 px
# (étapes 7, 8, 10) : on mesure l'effet des données, pas celui d'un nouveau réglage.
# Les résultats sont ajoutés ligne par ligne (reprise possible si le script est interrompu).
# Rscript src/p4_invest_resolution.R            (tout le plan)
# Rscript src/p4_invest_resolution.R 128 0.5 2  (une résolution, une fraction, un tirage : un processus par condition,
#   pour que la mémoire GPU partagée d'Apple, que R libère mal, soit rendue au système entre deux conditions)
suppressMessages({ library(e1071); library(ranger) })
source("src/p4_eval.R"); source("src/p4_nn.R")
OUT <- "reports/metrics/p4_invest_resolution.csv"
hp <- function(f) read.csv(file.path("reports/metrics/p4_models", f))[1, ]
svm_hp <- hp("svm_rbf.csv"); rf_hp <- hp("random_forest.csv"); cnn_hp <- hp("cnn.csv")
done <- if (file.exists(OUT)) read.csv(OUT) else NULL
is_done <- function(m, r, f, s) !is.null(done) && any(done$modele == m & done$res == r & done$frac == f & done$tirage == s)

sub_train <- function(y, frac, seed) {             # sous-échantillon stratifié du train
  set.seed(1000 + seed); unlist(lapply(split(seq_along(y), y), function(i) sample(i, round(frac * length(i)))))
}
fit_svm <- function(Xa, ya, Xb) {
  k <- svm_hp$k; pc <- p4_pca(Xa, k); s <- apply(pc$train, 2, sd)
  m <- svm(scale(pc$train, FALSE, s), factor(ya, 0:1), kernel = "radial", cost = svm_hp$C, gamma = svm_hp$gamma_relatif / k, scale = FALSE)
  lapply(Xb, function(X) { dv <- attr(predict(m, scale(pc$proj(X), FALSE, s), decision.values = TRUE), "decision.values")
                           if (colnames(dv) == "0/1") -dv[, 1] else dv[, 1] })
}
fit_rf <- function(Xa, ya, Xb) {
  # mtry retenu à 64 px exprimé en fraction de sqrt(p), pour rester comparable quand p change
  mt <- max(1, round(rf_hp$mtry / 64 * sqrt(ncol(Xa))))
  nm <- function(X) { colnames(X) <- paste0("px", seq_len(ncol(X))); X }
  Xa <- nm(Xa); Xb <- lapply(Xb, nm)
  m <- ranger(x = Xa, y = factor(ya, 0:1), num.trees = 300, mtry = mt, min.node.size = rf_hp$min_node,
              probability = TRUE, seed = P4_SEED, num.threads = 8)
  lapply(Xb, function(X) predict(m, X)$predictions[, "1"])
}
# CNN : early stopping sur 20 % du sous-échantillon (meilleurs poids) ; translation proportionnelle à la résolution
fit_cnn <- function(Xa, ya, Xb) {
  ho <- p4_holdout(ya); fi <- setdiff(seq_along(ya), ho)
  r <- p4_nn_train(Xa[fi, ], ya[fi], cnn = TRUE, epochs = 30, dropout = cnn_hp$dropout, wd = cnn_hp$wd,
                   shift = round(cnn_hp$shift * sqrt(ncol(Xa)) / 64), X_hold = Xa[ho, ], y_hold = ya[ho], keep_best = TRUE)
  out <- lapply(Xb, function(X) p4_nn_predict(r$net, X, TRUE))
  rm(r); gc()          # libère la mémoire GPU (MPS) : sinon elle s'accumule d'un apprentissage à l'autre
  out
}
fits <- list(svm_rbf = fit_svm, random_forest = fit_rf, cnn = fit_cnn)

args <- as.numeric(commandArgs(TRUE))
RES <- if (length(args) >= 1) args[1] else P4_RES
FRACS <- if (length(args) >= 2) args[2] else c(0.1, 0.25, 0.5, 1)
TIRAGES <- if (length(args) >= 3) args[3] else 1:3
for (r in RES) {
  d <- load_p4(r); itr <- which(d$split == "train")
  Xv <- d$X[d$split == "val", ]; Xt <- d$X[d$split == "test", ]
  yv <- d$y[d$split == "val"]; yt <- d$y[d$split == "test"]
  for (f in FRACS) for (s in TIRAGES) {
    i <- itr[sub_train(d$y[itr], f, s)]
    for (m in names(fits)) {
      if (is_done(m, r, f, s)) next
      t0 <- Sys.time(); p <- fits[[m]](d$X[i, ], d$y[i], list(Xv, Xt))
      row <- data.frame(modele = m, res = r, frac = f, tirage = s, n_train = length(i),
                        auc_val = p4_auc(yv, p[[1]]), auc_test = p4_auc(yt, p[[2]]),
                        secondes = as.numeric(difftime(Sys.time(), t0, units = "secs")))
      print(row, digits = 4)
      write.table(row, OUT, sep = ",", append = file.exists(OUT), col.names = !file.exists(OUT), row.names = FALSE)
    }
  }
}
