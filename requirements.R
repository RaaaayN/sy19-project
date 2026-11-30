# Installe les paquets R du projet : Rscript requirements.R
options(repos = "https://cloud.r-project.org")
pk <- c("ggplot2", "patchwork", "glmnet", "MASS", "e1071", "ranger", "irlba", "pROC",
        "testthat", "rmarkdown", "knitr", "torch")
install.packages(setdiff(pk, rownames(installed.packages())))
# torch : après installation, lancer une fois torch::install_torch() (télécharge libtorch)
