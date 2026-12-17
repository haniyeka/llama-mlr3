test_that("Input validation for regressor and data parameters in regression function", {
  # NULL regressor
  expect_error(regression(regressor = NULL, data = d), 
               "Need regressor!")
  # NULL data
  expect_error(regression(regressor = testregressor, data = NULL), 
               "Must inherit from class 'llama.data', but has class 'NULL'")
  
  # correct data and regressor
  expect_silent(regression(regressor = testregressor, data = d))
  
  # NA save.models
  expect_silent(regression(regressor = testregressor, data = d, save.models = NA))
  
  # use weights
  expect_silent(regression(regressor = testregressor, data = d, use.weights = TRUE))
  # don't use weights
  expect_silent(regression(regressor = testregressor, data = d, use.weights = FALSE))
})

test_that("Functionality test",{
  # correct data and regressor
  expect_silent(regression(regressor = testregressor, data = d))
})

test_that("regression predicts",{
  set.seed(123)
  res = regression(regressor = testregressor, data = d)
  algs = rep(c("b", "c"),10)
  scores = rep(c(0.5, 0.5),10)
  expect_equal(res$predictions$algorithm, factor(algs))
  expect_equal(res$predictions$score, scores)
})

test_that("regression returns predictor",{
  set.seed(123)
  res = regression(regressor = testregressor, data = d)
  fold$id = 1:10
  
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  
  algs = rep(c("b", "c"),10)
  scores = rep(c(0.5, 0.5),10)
  expect_equal(preds$algorithm, factor(algs))
  expect_equal(preds$score, scores)
})

test_that("regression returns predictor that works without IDs",{
  set.seed(123)
  res = regression(regressor = testregressor, data = d)
  fold$id = 1:10
  
  set.seed(123)
  preds = res$predictor(fold[d$features])
  expect_equal(unique(preds$id), 1:10)
  
  algs = rep(c("b", "c"),10)
  scores = rep(c(0.5, 0.5),10)
  expect_equal(preds$algorithm, factor(algs))
  expect_equal(preds$score, scores)
})

test_that("regression raises error without regressor", {
  expect_error(regression())
})

test_that("regression raises error without data", {
  expect_error(regression(testregressor))
})

test_that("regression raises error without train/test split", {
  expect_error(regression(testregressor, dnosplit), "Need data with train/test split!")
})

test_that("regression takes a single regressor, not a list", {
  expect_error(regression(regressor = list(testregressor), data = d), "Need regressor!")
  expect_error(regression(regressor = list(testregressor, testregressor), data = d), "Need regressor!")
})

test_that("regression returns standard errors if the regressor predicts them", {
  learner = lrn("regr.featureless", predict_type = "se")
  res = regression(regressor = learner, data = d)
  expect_true("se" %in% names(res$predictions))
  expect_false(anyNA(res$predictions$se))

  fold$id = 1:10
  preds = res$predictor(fold)
  expect_true("se" %in% names(preds))
  expect_false(anyNA(preds$se))
})

test_that("regression standard errors are those of the regressor", {
  set.seed(1)
  x = runif(30)
  data = input(data.frame(id = 1:30, x = x),
               data.frame(id = 1:30, b = 1 + x + rnorm(30, 0, 0.3), c = 2 - x + rnorm(30, 0, 0.3)))
  data$train = list(1:20)
  data$test = list(21:30)
  attr(data, "hasSplits") = TRUE
  learner = lrn("regr.lm", predict_type = "se")
  res = regression(learner, data)

  check = function(preds, train, test) {
    for (alg in c("b", "c")) {
      task = as_task_regr(data.frame(y = train[[alg]], x = train$x), target = "y")
      expected = learner$clone(deep = TRUE)$train(task)$predict_newdata(data.frame(x = test$x))
      p = preds[preds$algorithm == alg, ]
      p = p[match(test$id, p$id), ]
      expect_equal(p$score, expected$response)
      expect_equal(p$se, expected$se)
    }
  }
  check(res$predictions, data$data[1:20, ], data$data[21:30, ])
  new = data$data[c(5, 2, 9), ]
  check(res$predictor(new), data$data, new)
})

test_that("regression with a combiner works if the regressor predicts standard errors", {
  set.seed(1)
  x = runif(30)
  data = input(data.frame(id = 1:30, x = x),
               data.frame(id = 1:30, b = 1 + x + rnorm(30, 0, 0.3), c = 2 - x + rnorm(30, 0, 0.3)))
  data$train = list(1:20)
  data$test = list(21:30)
  attr(data, "hasSplits") = TRUE
  res = regression(lrn("regr.lm"), data, combine = lrn("classif.rpart"))
  res.se = regression(lrn("regr.lm", predict_type = "se"), data, combine = lrn("classif.rpart"))

  # the combiner predicts an algorithm, which has no standard error
  expect_equal(res.se$predictions, res$predictions)
  expect_equal(res.se$predictor(data$data), res$predictor(data$data))
})

test_that("regression standard errors with algorithm features belong to their instance", {
  set.seed(1)
  x = runif(30)
  data = input(data.frame(id = 1:30, x = x),
               data.frame(id = 1:30, b = 1 + x + rnorm(30, 0, 0.3), c = 2 - x + rnorm(30, 0, 0.3), d = 1.5 + rnorm(30, 0, 0.3)),
               algorithmFeatures = data.frame(algo = c("b", "c", "d"), f = c(1, 2, 4)))
  # the order of the instances is different for each algorithm
  data$data = data$data[sample(nrow(data$data)), ]
  rownames(data$data) = NULL
  data$train = list(which(data$data$id <= 20))
  data$test = list(which(data$data$id > 20))
  attr(data, "hasSplits") = TRUE
  learner = lrn("regr.lm", predict_type = "se")
  res = regression(learner, data)

  check = function(preds, train, test) {
    task = as_task_regr(train[c("performance", "x", "f")], target = "performance")
    expected = learner$clone(deep = TRUE)$train(task)$predict_newdata(test[c("x", "f")])
    expect_equal(nrow(preds), nrow(test))
    p = preds[match(paste(test$id, test$algo), paste(preds$id, preds$algorithm)), ]
    expect_equal(p$score, expected$response)
    expect_equal(p$se, expected$se)
  }
  check(res$predictions, data$data[data$train[[1]], ], data$data[data$test[[1]], ])
  new = data$data[data$data$id %in% c(5, 2, 9), ]
  check(res$predictor(new), data$data, new)
})

test_that("regression standard errors with ranger are those of ranger", {
  # ranger is the random forest that predicts standard errors in mlr3
  # (regr.randomForest doesn't)
  skip_if_not_installed("ranger")
  set.seed(1)
  x = runif(40)
  data = input(data.frame(id = 1:40, x = x),
               data.frame(id = 1:40, b = 1 + x + rnorm(40, 0, 0.3), c = 2 - x + rnorm(40, 0, 0.3)))
  data$train = list(1:30)
  data$test = list(31:40)
  attr(data, "hasSplits") = TRUE
  learner = lrn("regr.ranger", predict_type = "se", num.trees = 50, seed = 1, num.threads = 1)
  # ranger warns that it doesn't calibrate the standard errors when it
  # predicts 20 instances or fewer; that is expected here
  quiet = function(expr) withCallingHandlers(expr, warning = function(w) {
    if(grepl("no calibration performed", conditionMessage(w))) invokeRestart("muffleWarning")
  })
  res = quiet(regression(learner, data))

  check = function(preds, train, test) {
    expect_false(anyNA(preds$se))
    expect_true(all(preds$se > 0))
    for (alg in c("b", "c")) {
      task = as_task_regr(data.frame(y = train[[alg]], x = train$x), target = "y")
      expected = quiet(learner$clone(deep = TRUE)$train(task)$predict_newdata(data.frame(x = test$x)))
      p = preds[preds$algorithm == alg, ]
      p = p[match(test$id, p$id), ]
      expect_equal(p$score, expected$response)
      expect_equal(p$se, expected$se)
    }
  }
  check(res$predictions, data$data[1:30, ], data$data[31:40, ])
  new = data$data[c(5, 2, 9), ]
  check(quiet(res$predictor(new)), data$data, new)
})
