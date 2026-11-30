# Projet 4 : chargement de PneumoniaMNIST (MedMNIST v3, Zenodo) en R pur, sans Python.
# Usage : source("src/p4_data.R"); d <- load_p4(64)     # liste X (n x p, valeurs 0-1), y, split, res
#         Rscript src/p4_data.R                          # télécharge et met en cache 28, 64, 128
# Étiquettes : 0 = normal, 1 = pneumonie. Découpage officiel : train 4 708, val 524, test 624.

P4_DIR <- "data/medmnist"
P4_URL <- "https://zenodo.org/records/10519652/files/pneumoniamnist%s.npz?download=1"
P4_RES <- c(28, 64, 128)
P4_SPLITS <- c("train", "val", "test")

# Lecteur .npy minimal (formats v1 à v3, uint8, ordre C) : suffit pour les fichiers MedMNIST.
read_npy <- function(path) {
  con <- file(path, "rb"); on.exit(close(con))
  stopifnot(identical(readBin(con, "raw", 6), as.raw(c(0x93, charToRaw("NUMPY")))))
  major <- readBin(con, "integer", 1, size = 1); readBin(con, "integer", 1, size = 1)
  hlen <- readBin(con, "integer", 1, size = if (major == 1) 2 else 4, signed = FALSE, endian = "little")
  h <- rawToChar(readBin(con, "raw", hlen))
  if (!grepl("'descr': '\\|u1'", h) || grepl("'fortran_order': True", h)) stop("format non géré : ", h)
  dims <- as.integer(strsplit(gsub("[^0-9,]", "", sub(".*'shape': \\(([^)]*)\\).*", "\\1", h)), ",")[[1]])
  v <- as.integer(readBin(con, "raw", prod(dims)))
  list(v = v, dims = dims)
}

p4_npz <- function(res) file.path(P4_DIR, sprintf("pneumoniamnist%s.npz", if (res == 28) "" else paste0("_", res)))

download_p4 <- function(res) {
  f <- p4_npz(res)
  if (!file.exists(f)) {
    dir.create(P4_DIR, recursive = TRUE, showWarnings = FALSE)
    download.file(sprintf(P4_URL, if (res == 28) "" else paste0("_", res)), f, mode = "wb", quiet = TRUE)
  }
  f
}

# Images en matrice n x (res*res) : ligne = image, pixels rangés ligne par ligne (ordre C de numpy).
# Stockage du cache en raw (1 octet par pixel) ; conversion en double à la lecture.
load_p4 <- function(res = 64) {
  cache <- file.path(P4_DIR, sprintf("p4_%d.rds", res))
  if (!file.exists(cache)) {
    tmp <- tempfile(); dir.create(tmp); on.exit(unlink(tmp, recursive = TRUE))
    unzip(download_p4(res), exdir = tmp)
    parts <- lapply(P4_SPLITS, function(s) {
      im <- read_npy(file.path(tmp, paste0(s, "_images.npy")))
      lb <- read_npy(file.path(tmp, paste0(s, "_labels.npy")))
      stopifnot(im$dims[2] == res, im$dims[3] == res, lb$dims[1] == im$dims[1])
      list(X = matrix(as.raw(im$v), nrow = im$dims[1], byrow = TRUE), y = lb$v, split = rep(s, im$dims[1]))
    })
    saveRDS(list(X = do.call(rbind, lapply(parts, `[[`, "X")), y = unlist(lapply(parts, `[[`, "y")),
                 split = unlist(lapply(parts, `[[`, "split"))), cache)
  }
  d <- readRDS(cache)
  X <- matrix(as.integer(d$X) / 255, nrow = nrow(d$X))
  list(X = X, y = d$y, split = factor(d$split, P4_SPLITS), res = res)
}

# Vecteur de pixels -> matrice res x res à l'endroit (pour image() : transposer et retourner).
p4_img <- function(px, res = sqrt(length(px))) matrix(px, res, res, byrow = TRUE)
p4_show <- function(px, ...) {
  m <- p4_img(px)
  image(t(m)[, nrow(m):1], col = gray.colors(256, 0, 1), axes = FALSE, asp = 1, useRaster = TRUE, ...)
}

if (sys.nframe() == 0) for (r in P4_RES) {
  d <- load_p4(r)
  cat(sprintf("%3d px : %d images, %d pixels ; ", r, nrow(d$X), ncol(d$X)))
  print(table(d$split, d$y))
}
