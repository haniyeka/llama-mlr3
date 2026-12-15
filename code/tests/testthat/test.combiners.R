# combiners (stacking) in the smallest cases, and with save.models

test_that("cluster works with a combiner and a single clusterer", {
  res = cluster(list(testclusterer, .combine = lrn("classif.rpart")), d)
  expect_equal(unique(res$predictions$id), 11:20)
  expect_true(all(res$predictions$algorithm %in% c("b", "c")))

  fold$id = 1:10
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_true(all(preds$algorithm %in% c("b", "c")))
})

test_that("regressionPairs works with a combiner and only two algorithms", {
  for (use.weights in c(TRUE, FALSE)) {
    res = regressionPairs(lrn("regr.rpart"), d, combine = lrn("classif.rpart"), use.weights = use.weights)
    expect_equal(unique(res$predictions$id), 11:20)
    expect_true(all(res$predictions$algorithm %in% c("b", "c")))

    fold$id = 1:10
    preds = res$predictor(fold)
    expect_equal(unique(preds$id), 1:10)
    expect_true(all(preds$algorithm %in% c("b", "c")))
  }
})

test_that("combiners are saved with the data they were trained on and predict", {
  dir = tempfile()
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE))
  combiner = lrn("classif.rpart")
  saved = function(prefix) readRDS(paste(prefix, combiner$id, "combined", 1, "rds", sep = "."))

  prefix = file.path(dir, "cluster")
  cluster(list(testclusterer, testclusterer, .combine = combiner), d, save.models = prefix)
  s = saved(prefix)
  expect_equal(nrow(s$test.data), 10)
  expect_setequal(names(s$test.data), s$train.data$feature_names)

  prefix = file.path(dir, "regressionPairs")
  regressionPairs(lrn("regr.rpart"), d, combine = combiner, save.models = prefix)
  s = saved(prefix)
  expect_equal(nrow(s$test.data), 10)
  expect_setequal(names(s$test.data), s$train.data$feature_names)
})

# two clusters: a <= 1 and a > 1
LearnerClustSplit = R6::R6Class("LearnerClustSplit", inherit = mlr3cluster::LearnerClust,
  public = list(
    initialize = function() {
      super$initialize(id = "clust.split", feature_types = c("integer", "numeric"),
        predict_types = "partition", properties = c("partitional", "exclusive", "complete"))
    }
  ),
  private = list(
    .train = function(task) list(),
    .predict = function(task) list(partition = ifelse(task$data(cols = "a")$a > 1, 2L, 1L))
  )
)

test_that("cluster gives the combiner the same codes in training and prediction", {
  # c is best where a is 1, d where a is 2, b never
  instances = data.frame(a = rep(1:2, 5), b = 2, c = rep(0:1, 5), d = rep(1:0, 5))
  data = list(data = rbind(cbind(instances, id = 1:10), cbind(instances, id = 11:20)),
    train = list(1:10), test = list(11:20), features = "a", ids = "id",
    minimize = TRUE, performance = c("b", "c", "d"), best = rep(c("c", "d"), 10))
  class(data) = "llama.data"
  attr(data, "hasSplits") = TRUE

  # records the codes it is given, as a named vector: names are a, values X1
  seen = new.env()
  record = function(what, task) {
    values = unique(as.data.frame(task$data(cols = c("a", "X1"))))
    seen[[what]] = c(seen[[what]], list(setNames(values$X1, values$a)[c("1", "2")]))
  }
  Recorder = R6::R6Class("Recorder", inherit = mlr3::LearnerClassifFeatureless,
    private = list(
      .train = function(task) { record("train", task); super$.train(task) },
      .predict = function(task) { record("predict", task); super$.predict(task) }
    )
  )

  res = cluster(list(LearnerClustSplit$new(), .combine = Recorder$new()), data)
  res$predictor(data$data)

  # position of the chosen algorithm in data$performance: c is 2, d is 3
  codes = c("1" = 2, "2" = 3)
  expect_equal(seen$train, list(codes, codes))
  expect_equal(seen$predict, list(codes, codes))
})
