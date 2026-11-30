# Projet 4 : protocole commun.
# - Résolution principale 64 px (l'investigation 1 fait varier 28 / 64 / 128).
# - Hyperparamètres : CV stratifiée 5 plis sur le train (ou OOB, ou validation pour l'early stopping du CNN).
#   Toute transformation apprise (ACP, standardisation) est réajustée dans chaque pli : pas de fuite.
# - Seuil de décision : maximise l'indice de Youden (sensibilité + spécificité - 1) sur la validation.
# - Test (624 images, échantillon officiel de Kermany et al.) : évalué une fois, jamais utilisé pour choisir.
suppressMessages({ library(pROC); library(irlba) })
source("src/p4_data.R")
P4_MAIN_RES <- 64
P4_SEED <- 19

p4_auc <- function(y, p) as.numeric(auc(roc(y, p, quiet = TRUE, direction = "<", levels = 0:1)))

p4_metrics <- function(y, p, thr) {
  r <- roc(y, p, quiet = TRUE, direction = "<", levels = 0:1); ci <- ci.auc(r, method = "delong")
  yhat <- as.integer(p >= thr)
  tp <- sum(yhat & y); fp <- sum(yhat & !y); fn <- sum(!yhat & y); tn <- sum(!yhat & !y)
  sens <- tp / (tp + fn); spec <- tn / (tn + fp); prec <- if (tp + fp) tp / (tp + fp) else 0
  data.frame(auc = ci[2], auc_bas = ci[1], auc_haut = ci[3], sensibilite = sens, specificite = spec,
             exactitude_equilibree = (sens + spec) / 2, exactitude = (tp + tn) / length(y),
             f1 = if (prec + sens) 2 * prec * sens / (prec + sens) else 0, seuil = thr,
             tp = tp, fp = fp, fn = fn, tn = tn)
}

p4_youden <- function(y, p) {
  r <- roc(y, p, quiet = TRUE, direction = "<", levels = 0:1)
  as.numeric(coords(r, "best", best.method = "youden", ret = "threshold", transpose = FALSE)[1, 1])
}

# Plis stratifiés : même proportion de pneumonies dans chaque pli.
p4_folds <- function(y, k = 5, seed = P4_SEED) {
  set.seed(seed); f <- integer(length(y))
  for (cl in unique(y)) { i <- which(y == cl); f[i] <- sample(rep_len(1:k, length(i))) }
  f
}

# ACP apprise sur Xtr seulement (irlba : k premières composantes) ; renvoie les scores et un projecteur.
p4_pca <- function(Xtr, k) {
  mu <- colMeans(Xtr)
  s <- irlba(sweep(Xtr, 2, mu), nv = k, nu = 0)
  proj <- function(X) sweep(X, 2, mu) %*% s$v
  list(train = proj(Xtr), proj = proj, v = s$v, mu = mu, sdev = s$d / sqrt(nrow(Xtr) - 1))
}

# Validation croisée générique. fit(Xa, ya, Xb) renvoie les probabilités sur Xb. Renvoie l'AUC moyenne.
p4_cv_auc <- function(X, y, fit, folds = p4_folds(y)) {
  mean(sapply(sort(unique(folds)), function(f) {
    a <- folds != f; p4_auc(y[!a], fit(X[a, , drop = FALSE], y[a], X[!a, , drop = FALSE]))
  }))
}

# Sauvegarde des probabilités val/test et des métriques (seuil de Youden choisi sur la validation).
p4_save <- function(name, d, p_val, p_test, extra = list(), prefix = "p4") {
  dir.create("reports/preds", recursive = TRUE, showWarnings = FALSE)
  dir.create("reports/metrics/p4_models", recursive = TRUE, showWarnings = FALSE)
  yv <- d$y[d$split == "val"]; yt <- d$y[d$split == "test"]
  saveRDS(list(val = data.frame(y = yv, p = p_val), test = data.frame(y = yt, p = p_test)),
          sprintf("reports/preds/%s_%s.rds", prefix, name))
  thr <- p4_youden(yv, p_val)
  m <- rbind(cbind(modele = name, jeu = "val", p4_metrics(yv, p_val, thr)),
             cbind(modele = name, jeu = "test", p4_metrics(yt, p_test, thr)))
  for (k in names(extra)) m[[k]] <- extra[[k]]
  write.csv(m, sprintf("reports/metrics/p4_models/%s.csv", name), row.names = FALSE)
  print(m[, c("modele", "jeu", "auc", "sensibilite", "specificite", "exactitude_equilibree", "seuil")], digits = 3)
  invisible(m)
}
