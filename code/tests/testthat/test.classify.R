test_that("Input validation for classifier and data parameters in classify function", {
  # NULL classifier
  expect_error(classify(classifier = NULL, data = d), 
               "Need classifier or list of classifiers!")
  # NULL data
  expect_error(classify(classifier = testclassifier, data = NULL), 
               "Must inherit from class 'llama.data', but has class 'NULL'")
  
  # correct data and classifier
  expect_silent(classify(classifier = testclassifier, data = d))
  # list of classifiers 
  expect_silent(classify(classifier = list(testclassifier, testclassifier), data = d))
  
  # NA save.models
  expect_silent(classify(classifier = testclassifier, data = d, save.models = NA))
  
  # use weights
  expect_silent(classify(classifier = testclassifier, data = d, use.weights = TRUE))
  # don't use weights
  expect_silent(classify(classifier = testclassifier, data = d, use.weights = FALSE))
  # non boolean weights
  expect_error(classify(classifier = testclassifier, data = d, use.weights = "not a boolean"))
})

test_that("Functionality test",{
  # correct data and classifier
  expect_silent(classify(classifier = testclassifier, data = d))
  # list of classifiers 
  expect_silent(classify(classifier = list(testclassifier, testclassifier), data = d))
  
})

test_that("classify classifies",{
  set.seed(123)
  res = classify(classifier = testclassifier, data = d)
  scores = rep(c(1, 0),10)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  expect_equal(res$predictions$score, scores)
})

test_that("classify returns predictor",{
  set.seed(123)
  res = classify(classifier = testclassifier, data = d)
  fold$id = 1:10
  
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  
  scores = rep(c(1, 0),10)
  # same seed, same test instances: the predictor reproduces classify's predictions
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, scores)
})

test_that("classify returns predictor that works without IDs",{
  set.seed(123)
  res = classify(classifier = testclassifier, data = d)
  fold$id = 1:10
  
  set.seed(123)
  preds = res$predictor(fold[d$features])
  expect_equal(unique(preds$id), 1:10)
  
  scores = rep(c(1, 0),10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, scores)
})

test_that("classify raises error without classifier", {
  expect_error(classify())
})

test_that("classify raises error without data", {
  expect_error(classify(testclassifier))
})

test_that("classify raises error without train/test split", {
  expect_error(classify(testclassifier, dnosplit), "Need data with train/test split!")
})

test_that("classify takes list of classifiers", {
  set.seed(123)
  res = classify(classifier=list(testclassifier, testclassifier, testclassifier), d)
  expect_equal(unique(res$predictions$id), 11:20)
  
  
  scores = c(2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  expect_equal(res$predictions$score, scores)
  
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold)
  
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, scores)
})

test_that("classify takes list of classifiers and combination function", {
  set.seed(123)
  res = classify(classifier=list(foo, foo, foo, .combine=othertestclassifier), e)
  expect_equal(unique(res$predictions$id), 11:20)
  
  algs = c("a", "b", "b", "a", "b", "a", "a", "b", "a", "b", "b", "a", "a", "b", "a", "b", "a", "b", "a", "b")
  scores = rep(c(1,0),10)
  expect_equal(res$predictions$algorithm, factor(algs))
  expect_equal(res$predictions$score, scores)
  
  folde$id = 1:10
  set.seed(123)
  preds = res$predictor(folde)
  algs = c("a", "b", "b", "a", "a", "b", "b", "a", "b", "a", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a")

  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, factor(algs))
  expect_equal(preds$score, scores)
})

test_that("classify ensemble does majority voting by default", {
  set.seed(123)
  res = classify(classifier=list(testclassifier, othertestclassifier, othertestclassifier), e)
  expect_equal(unique(res$predictions$id), 11:20)
  
  algs = c("a", "b", "b", "a", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a", "b", "a", "a", "b", "a", "b")
  scores = c(2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1)
  expect_equal(res$predictions$algorithm, factor(algs))
  expect_equal(res$predictions$score, scores)
  
  folde$id = 1:10
  set.seed(123)
  preds = res$predictor(folde)

  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, factor(algs))
  expect_equal(preds$score, scores)
  
})

# the feature f says which algorithm is best, so the models are always certain
# (probabilities 0 and 1) and have to agree with the predicted labels
cprob.data = data.frame(id = 1:27, f = rep(1:3, 9))
cprob.data = cbind(cprob.data, a = ifelse(cprob.data$f == 1, 1, 100),
  b = ifelse(cprob.data$f == 2, 1, 100), c = ifelse(cprob.data$f == 3, 1, 100))
cprob.data = input(cprob.data[c("id", "f")], cprob.data[c("id", "a", "b", "c")])
cprob.data$train = list(1:18)
cprob.data$test = list(19:27)
attr(cprob.data, "hasSplits") = TRUE

test_that("classify works with probabilities", {
  skip_if_not_installed("rpart")
  labels = lrn("classif.rpart", minsplit = 2, cp = 0)
  probs = lrn("classif.rpart", minsplit = 2, cp = 0, predict_type = "prob")

  res = classify(classifier=probs, cprob.data)
  expect_ranked_predictions(res$predictions, 19:27, c("a", "b", "c"))
  first = res$predictions[!duplicated(res$predictions$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 3))
  expect_equal(first$score, rep(1, 9))

  res.labels = classify(classifier=labels, cprob.data)
  expect_equal(res$predictions, res.labels$predictions)
  expect_equal(res$predictor(cprob.data$data), res.labels$predictor(cprob.data$data))
})

test_that("classify ensembles add up probabilities", {
  skip_if_not_installed("rpart")
  probs = lrn("classif.rpart", minsplit = 2, cp = 0, predict_type = "prob")
  labels = lrn("classif.rpart", minsplit = 2, cp = 0)

  # three models that agree: the best algorithm gets all three votes
  res = classify(classifier=list(probs, probs, labels), cprob.data)
  first = res$predictions[!duplicated(res$predictions$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 3))
  expect_equal(first$score, rep(3, 9))
  preds = res$predictor(cprob.data$data)
  first = preds[!duplicated(preds$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 9))

  # the probabilities of an instance add up to 1 for each model
  res = classify(classifier=list(probtestclassifier, probtestclassifier), d)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  expect_equal(as.vector(tapply(res$predictions$score, res$predictions$id, sum)), rep(2, 10))
})

test_that("classify works with probabilities and a combination function", {
  skip_if_not_installed("rpart")
  probs = lrn("classif.rpart", minsplit = 2, cp = 0, predict_type = "prob")
  res = classify(classifier=list(probs, probs, .combine=probs), cprob.data)
  first = res$predictions[!duplicated(res$predictions$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 3))
  preds = res$predictor(cprob.data$data)
  first = preds[!duplicated(preds$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 9))
})


test_that("classify gives weights to the combiner only if the combiner supports them", {
  # the per-fold combiner task is saved with save.models; its weights role
  # shows whether weights were given
  combiner_weights = function(classifiers, combiner) {
    prefix = file.path(tempfile(), "m")
    dir.create(dirname(prefix))
    on.exit(unlink(dirname(prefix), recursive = TRUE))
    classify(classifier = c(classifiers, .combine = combiner), data = d, save.models = prefix)
    saved = readRDS(paste(prefix, combiner$id, "combined", 1, "rds", sep = "."))
    length(saved$train.data$col_roles$weights_learner) > 0
  }
  # base learners without weights, combiner with weights
  expect_true(combiner_weights(list(foo, foo), testclassifier))
  # base learners with weights, combiner without weights
  expect_false(combiner_weights(list(testclassifier, testclassifier), othertestclassifier))
})
