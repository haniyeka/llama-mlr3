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
