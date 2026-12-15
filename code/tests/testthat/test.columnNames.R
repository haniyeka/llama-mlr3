# llama adds its own target and weights columns to the training data; features
# with these names must not collide with them.

rename_feature = function(data, new) {
  old = data$features[1]
  names(data$data)[names(data$data) == old] = new
  data$features[1] = new
  data
}

# a model must give the same results whatever its feature is called
expect_same_with_renamed_feature = function(build, data) {
  ref = build(data)
  ref.preds = ref$predictor(data$data)
  for (new in c("target", "weights")) {
    renamed = rename_feature(data, new)
    res = build(renamed)
    expect_equal(res$predictions, ref$predictions, info = new)
    expect_equal(res$predictor(renamed$data), ref.preds, info = new)
  }
}

rpart = function() lrn("classif.rpart")
regr = function() lrn("regr.rpart")

test_that("classify works with features called target and weights", {
  expect_same_with_renamed_feature(function(x) classify(rpart(), x), d)
  expect_same_with_renamed_feature(function(x) classify(list(rpart(), rpart(), .combine = rpart()), x), d)
})

test_that("classifyPairs works with features called target and weights", {
  expect_same_with_renamed_feature(function(x) classifyPairs(rpart(), x), d)
  expect_same_with_renamed_feature(function(x) classifyPairs(rpart(), x, combine = rpart()), d)
})

test_that("regression works with features called target and weights", {
  expect_same_with_renamed_feature(function(x) regression(regr(), x), d)
  expect_same_with_renamed_feature(function(x) regression(regr(), x, combine = rpart()), d)
  expect_same_with_renamed_feature(function(x) regression(regr(), x), d.algo)
})

test_that("regressionPairs works with features called target and weights", {
  expect_same_with_renamed_feature(function(x) regressionPairs(regr(), x), d)
  expect_same_with_renamed_feature(function(x) regressionPairs(regr(), x, combine = rpart()), d.three)
  expect_same_with_renamed_feature(function(x) regressionPairs(regr(), x), d.algo)
})

test_that("cluster with a combiner works with features called target and weights", {
  expect_same_with_renamed_feature(
    function(x) cluster(list(testclusterer, testclusterer, .combine = rpart()), x), d)
})

test_that("imputeCensored works with features called target and weights", {
  data = list(data = data.frame(a = 1:10, p = c(1:5, rep(3, 5)), s = rep(c(TRUE, FALSE), each = 5)),
    features = "a", performance = "p", success = "s", best = rep("p", 10))
  class(data) = "llama.data"
  ref = imputeCensored(data, regr())
  for (new in c("target", "weights")) {
    res = imputeCensored(rename_feature(data, new), regr())
    expect_equal(res$data$p, ref$data$p, info = new)
  }
})
