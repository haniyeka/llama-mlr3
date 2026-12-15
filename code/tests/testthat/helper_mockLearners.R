testclassifier = lrn("classif.featureless")
testclassifier$properties = c("twoclass", "multiclass", "weights")
testclassifier$id = "classif.test"
testclassifier$packages = "llama"

tuningtestclassifier = lrn("classif.ranger")

natestclassifier = lrn("classif.featureless")
natestclassifier$properties = c("twoclass", "multiclass", "weights", "missings")
natestclassifier$id = "classif.natest"
natestclassifier$packages = "llama"

othertestclassifier = lrn("classif.featureless")
othertestclassifier$properties = c("twoclass", "multiclass")
othertestclassifier$id = "classif.natest"
othertestclassifier$packages = "llama"

foo = lrn("classif.featureless")
foo$properties = c("twoclass", "multiclass")
foo$id = "classif.ftest"
foo$packages = "llama"

idtestclassifier = lrn("classif.featureless")
idtestclassifier$properties = c("twoclass", "multiclass", "weights")
idtestclassifier$id = "classif.idtest"
idtestclassifier$packages = "llama"

probtestclassifier = lrn("classif.featureless")
probtestclassifier$properties = c("twoclass", "multiclass", "weights")
probtestclassifier$id = "classif.ptest"
probtestclassifier$packages = "llama"
probtestclassifier$predict_type = "prob"

testregressor = lrn("regr.featureless")
testregressor$properties = c("weights")
testregressor$id = "regr.test"
testregressor$packages = "llama"

algotestregressor <- lrn("regr.featureless")
algotestregressor$properties = c("weights")
algotestregressor$id = "regr.test"
algotestregressor$packages = "llama"

threealgotestregressor <- lrn("regr.featureless")
threealgotestregressor$properties = c("weights")
threealgotestregressor$id = "regr.test.algo.three"
threealgotestregressor$packages = "llama"

natestregressor <- lrn("regr.featureless")
natestregressor$properties = c("weights", "missings")
natestregressor$id = "regr.natest"
natestregressor$packages = "llama"


footestregressor <- lrn("regr.featureless")
footestregressor$properties = character(0)
footestregressor$id = "regr.footest"
footestregressor$packages = "llama"

testclusterer <- lrn("clust.featureless")
testclusterer$id = "cluster.test"
testclusterer$packages = "llama"
