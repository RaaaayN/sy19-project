# Projet 4 : réseaux de neurones avec le paquet R torch (MLP et CNN), partagés par les étapes 9, 10, 12, 13.
# Réglage : hold-out stratifié de 20 % *à l'intérieur du train* pour choisir les hyperparamètres et le nombre
# d'époques (early stopping) ; la validation officielle reste réservée au seuil, le test à l'évaluation finale.
suppressMessages(library(torch))
P4_DEVICE <- if (backends_mps_is_available()) torch_device("mps") else if (cuda_is_available()) torch_device("cuda") else torch_device("cpu")

p4_holdout <- function(y, frac = 0.2, seed = 19) {
  set.seed(seed); unlist(lapply(split(seq_along(y), y), function(i) sample(i, round(frac * length(i)))))
}

# MLP sur les pixels : deux couches cachées ReLU + dropout.
p4_mlp <- function(p, h, dropout) nn_sequential(
  nn_linear(p, h), nn_relu(), nn_dropout(dropout), nn_linear(h, h), nn_relu(), nn_dropout(dropout), nn_linear(h, 1))

# CNN : 3 blocs conv 3x3 -> batch norm -> ReLU -> max pooling, puis moyenne globale, dropout, sortie logit.
# La moyenne globale rend le réseau indépendant de la résolution (28, 64 ou 128 px) avec les mêmes poids.
p4_cnn <- nn_module(
  initialize = function(dropout = 0.3, ch = c(16, 32, 64)) {
    blk <- function(i, o) nn_sequential(nn_conv2d(i, o, 3, padding = 1), nn_batch_norm2d(o), nn_relu(), nn_max_pool2d(2))
    self$f <- nn_sequential(blk(1, ch[1]), blk(ch[1], ch[2]), blk(ch[2], ch[3]))
    self$drop <- nn_dropout(dropout); self$out <- nn_linear(ch[3], 1)
  },
  forward = function(x) {
    z <- self$f(x)
    self$out(self$drop(torch_flatten(nnf_adaptive_avg_pool2d(z, c(1, 1)), start_dim = 2)))
  })

# X : matrice n x p (pixels 0-1). Pour le CNN, remise en tenseur n x 1 x res x res (ordre ligne par ligne).
p4_tensor <- function(X, cnn) {
  t <- torch_tensor(X, dtype = torch_float())
  if (cnn) { r <- as.integer(sqrt(ncol(X))); t <- t$view(c(nrow(X), 1L, r, r)) }
  t
}

# Petite augmentation pour le CNN : translation aléatoire de +-shift pixels (pas de symétrie gauche-droite :
# le cœur est à gauche, une radio retournée n'est pas une radio plausible).
p4_shift <- function(x, shift) {
  if (shift == 0) return(x)
  dx <- sample(-shift:shift, 1); dy <- sample(-shift:shift, 1)
  torch_roll(x, shifts = c(dy, dx), dims = c(3, 4))
}

p4_nn_predict <- function(net, X, cnn, bs = 128) {
  net$eval(); out <- numeric(0)
  with_no_grad(for (b in split(seq_len(nrow(X)), ceiling(seq_len(nrow(X)) / bs)))
    out <- c(out, as.numeric(torch_sigmoid(net(p4_tensor(X[b, , drop = FALSE], cnn)$to(device = P4_DEVICE)))$cpu())))
  out
}

# Entraîne un réseau (Adam, entropie croisée binaire). Si X_hold est fourni : AUC hold-out à chaque époque,
# et (keep_best = TRUE) on garde les poids de la meilleure époque.
p4_nn_train <- function(X, y, cnn, epochs, h = 256, dropout = 0.3, wd = 0, lr = 1e-3, bs = 64, shift = 0,
                        X_hold = NULL, y_hold = NULL, keep_best = FALSE, seed = 19, verbose = FALSE) {
  set.seed(seed); torch_manual_seed(seed)
  net <- (if (cnn) p4_cnn(dropout) else p4_mlp(ncol(X), h, dropout))$to(device = P4_DEVICE)
  opt <- optim_adam(net$parameters, lr = lr, weight_decay = wd)
  Xt <- p4_tensor(X, cnn)$to(device = P4_DEVICE); yt <- torch_tensor(y, dtype = torch_float())$unsqueeze(2)$to(device = P4_DEVICE)
  hist <- numeric(0); best <- -Inf; best_state <- NULL
  for (e in seq_len(epochs)) {
    net$train()
    for (b in split(sample(nrow(X)), ceiling(seq_len(nrow(X)) / bs))) {
      xb <- Xt[b, ..]; if (cnn) xb <- p4_shift(xb, shift)
      opt$zero_grad()
      loss <- nnf_binary_cross_entropy_with_logits(net(xb), yt[b, ])
      loss$backward(); opt$step()
    }
    # Sur GPU Apple (mémoire unifiée), R ne voit pas la mémoire des tenseurs : sans gc() explicite, elle
    # s'accumule jusqu'à saturer la RAM et le swap (constaté en 128 px).
    invisible(gc(verbose = FALSE))
    if (!is.null(X_hold)) {
      hist[e] <- p4_auc(y_hold, p4_nn_predict(net, X_hold, cnn))
      if (verbose) cat(sprintf("  époque %2d  AUC hold-out %.4f\n", e, hist[e]))
      if (keep_best && hist[e] > best) {
        best <- hist[e]; best_state <- lapply(net$state_dict(), function(t) t$clone())
      }
    }
  }
  if (keep_best && !is.null(best_state)) net$load_state_dict(best_state)
  list(net = net, hist = hist)
}
