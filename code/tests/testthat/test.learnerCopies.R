# mlr3 learners are R6 objects and $train() changes them in place, so llama
# must train copies of the learners it is given. Otherwise every returned
# model is the user's learner, trained on whatever was trained last.

test_that("classifyPairs trains a separate model per pair", {
  learner = idtestclassifier$clone(deep = TRUE)
  res = classifyPairs(classifier = learner, data = d.three)
  expect_length(res$models, 3)
  expect_false(identical(res$models[[1]], res$models[[2]]))
  expect_false(identical(res$models[[2]], res$models[[3]]))
  # each pair model was trained on its own pair of algorithms
  pairs = lapply(res$models, function(m) sort(names(m$model$tab)))
  expect_setequal(pairs, list(c("b", "c"), c("b", "d"), c("c", "d")))
})

test_that("regressionPairs trains a separate model per pair", {
  learner = testregressor$clone(deep = TRUE)
  res = regressionPairs(regressor = learner, data = d.three)
  expect_length(res$models, 3)
  expect_false(identical(res$models[[1]], res$models[[2]]))
  expect_false(identical(res$models[[2]], res$models[[3]]))
})

test_that("regression trains a separate model per algorithm", {
  learner = testregressor$clone(deep = TRUE)
  res = regression(regressor = learner, data = d)
  expect_length(res$models, 2)
  expect_false(identical(res$models[[1]], res$models[[2]]))
})

test_that("the user's learner is not trained or changed", {
  for (f in list(
    function(l) classify(classifier = l, data = d),
    function(l) classifyPairs(classifier = l, data = d))) {
    learner = idtestclassifier$clone(deep = TRUE)
    f(learner)
    expect_null(learner$model)
  }
  for (f in list(
    function(l) regression(regressor = l, data = d),
    function(l) regressionPairs(regressor = l, data = d))) {
    learner = testregressor$clone(deep = TRUE)
    f(learner)
    expect_null(learner$model)
  }
})

test_that("reusing the learner doesn't change a returned model", {
  learner = idtestclassifier$clone(deep = TRUE)
  res = classifyPairs(classifier = learner, data = d.three)
  before = lapply(res$models, function(m) m$model$tab)
  classifyPairs(classifier = learner, data = d)
  expect_equal(lapply(res$models, function(m) m$model$tab), before)
})

test_that("tuneModel doesn't change the user's learner", {
  skip_if_not_installed("ranger")
  learner = tuningtestclassifier$clone(deep = TRUE)
  before = learner$param_set$values
  ps = paradox::ps(num.trees = paradox::p_int(lower = 1, upper = 20))
  design = as.data.frame(paradox::generate_design_random(ps, 3)$data)
  res = tuneModel(ldf = d, llama.fun = classify, learner = learner, design = design,
    metric = misclassificationPenalties, nfolds = 2L, quiet = TRUE)
  expect_equal(learner$param_set$values, before)
  expect_null(learner$model)
})
