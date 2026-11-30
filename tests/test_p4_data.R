# Depuis la racine : Rscript tests/test_p4_data.R
library(testthat)
source("src/p4_data.R")
test_that("tailles officielles, étiquettes binaires, pixels dans [0, 1]", {
  for (r in P4_RES) {
    d <- load_p4(r)
    expect_equal(as.vector(table(d$split)), c(4708, 524, 624))
    expect_equal(ncol(d$X), r * r)
    expect_setequal(unique(d$y), 0:1)
    expect_true(min(d$X) >= 0 && max(d$X) <= 1)
  }
})
test_that("même image et même étiquette d'une résolution à l'autre (ordre des pixels correct)", {
  a <- load_p4(28); b <- load_p4(64)
  expect_identical(a$y, b$y)
  # sous-échantillonner 64 px par moyenne de blocs doit ressembler à 28 px : corrélation forte
  i <- c(1, 2000, 5000)
  small <- function(px) { m <- p4_img(px); m[round(seq(1, 64, length.out = 28)), round(seq(1, 64, length.out = 28))] }
  for (k in i) expect_gt(cor(as.vector(small(b$X[k, ])), as.vector(p4_img(a$X[k, ]))), 0.9)
  # un ordre de pixels faux (transposé) corrèle nettement moins bien
  expect_lt(cor(as.vector(t(small(b$X[1, ]))), as.vector(p4_img(a$X[1, ]))),
            cor(as.vector(small(b$X[1, ])), as.vector(p4_img(a$X[1, ]))))
})
