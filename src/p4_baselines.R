# Projet 4, étape 4 : baselines. Rscript src/p4_baselines.R
# (1) classe majoritaire : tout prédire « pneumonie » (AUC 0,5 par construction) ;
# (2) logistique sur deux statistiques globales (intensité moyenne, contraste) : sans aucune forme.
source("src/p4_eval.R")
d <- load_p4(P4_MAIN_RES); s <- d$split
p4_save("majoritaire", d, rep(mean(d$y[s == "train"]), sum(s == "val")), rep(mean(d$y[s == "train"]), sum(s == "test")))
g <- data.frame(y = d$y, intensite = rowMeans(d$X), contraste = apply(d$X, 1, sd))
fit <- glm(y ~ intensite + contraste, binomial, g[s == "train", ])
print(summary(fit)$coefficients)
p4_save("intensite_contraste", d, predict(fit, g[s == "val", ], type = "response"),
        predict(fit, g[s == "test", ], type = "response"))
