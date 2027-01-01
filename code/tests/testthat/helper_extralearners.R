# mlr3extralearners (J48, OneR and other Weka learners) is not on CRAN, so
# llama only suggests it: load it for the tests when it is installed. Tests
# that need it skip when it is not.
if(requireNamespace("mlr3extralearners", quietly = TRUE)) {
    suppressPackageStartupMessages(library(mlr3extralearners))
}
