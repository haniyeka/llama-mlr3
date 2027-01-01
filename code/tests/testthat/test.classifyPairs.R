test_that("classifyPairs classifies", {
  set.seed(123)
  res = classifyPairs(classifier=idtestclassifier, data = d)
  expect_equal(unique(res$predictions$id), 11:20)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  expect_equal(res$predictions$score, rep(c(1, 0),10))
})

test_that("classifyPairs returns predictor", {
  set.seed(123)  
  res = classifyPairs(classifier=idtestclassifier, d)
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, rep(c(1, 0),10))
})

test_that("classifyPairs returns predictor that works without IDs", {
  set.seed(123)  
  res = classifyPairs(classifier=idtestclassifier, d)
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold[d$features])
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, rep(c(1, 0),10))
})

test_that("classifyPairs raises error without classifier", {
    expect_error(classifyPairs())
})

test_that("classifyPairs raises error without data", {
    expect_error(classifyPairs(testclassifier))
})

test_that("classifyPairs raises error without train/test split", {
    expect_error(classifyPairs(testclassifier, dnosplit), "Need data with train/test split!")
})

test_that("classifyPairs works with three algorithms", {
  set.seed(123)  
  res = classifyPairs(classifier=idtestclassifier, d.three)
  expect_equal(unique(res$predictions$id), 11:20)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c", "d"))
  # one vote per pair of algorithms: 3 pairs, so the scores of an instance add up to 3
  expect_equal(as.vector(tapply(res$predictions$score, res$predictions$id, sum)), rep(3, 10))
  
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, res$predictions$score)
})

test_that("classifyPairs respects minimize", {
  set.seed(123)
  res = classifyPairs(classifier=idtestclassifier, d)
  expect_equal(unique(res$predictions$id), 11:20)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  expect_equal(res$predictions$score, rep(c(1, 0),10))
  
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, rep(c(1, 0),10))
})

test_that("classifyPairs allows combination function", {
  set.seed(123)
  res = classifyPairs(classifier=idtestclassifier, e, combine=othertestclassifier)
  expect_equal(unique(res$predictions$id), 11:20)
  expect_equal(res$predictions$algorithm, factor(c("a", "b", "b", "a", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a", "b", "a", "a", "b", "b", "a")))
  expect_equal(res$predictions$score, rep(c(1, 0),10))
  
  fold$id = 1:10
  set.seed(123)
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, factor(c("b", "a", "b", "a", "b", "a", "a", "b", "b", "a", "a", "b", "b", "a", "a", "b", "a", "b", "a", "b")))
  expect_equal(preds$score, rep(c(1, 0),10))
})

# the feature f says which algorithm is best, so the pairwise models are always
# certain (probabilities 0 and 1) and have to agree with the predicted labels
prob.data = data.frame(id = 1:27, f = rep(1:3, 9))
prob.data = cbind(prob.data, a = ifelse(prob.data$f == 1, 1, 100),
  b = ifelse(prob.data$f == 2, 1, 100), c = ifelse(prob.data$f == 3, 1, 100))
prob.data = input(prob.data[c("id", "f")], prob.data[c("id", "a", "b", "c")])
prob.data$train = list(1:18)
prob.data$test = list(19:27)
attr(prob.data, "hasSplits") = TRUE

test_that("classifyPairs works with probabilities", {
  skip_if_not_installed("rpart")
  labels = lrn("classif.rpart", minsplit = 2, cp = 0)
  probs = lrn("classif.rpart", minsplit = 2, cp = 0, predict_type = "prob")

  res = classifyPairs(classifier=probs, prob.data)
  expect_ranked_predictions(res$predictions, 19:27, c("a", "b", "c"))
  first = res$predictions[!duplicated(res$predictions$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 3))
  expect_equal(first$score, rep(2, 9))

  res.labels = classifyPairs(classifier=labels, prob.data)
  expect_equal(res$predictions, res.labels$predictions)
  expect_equal(res$predictor(prob.data$data), res.labels$predictor(prob.data$data))
})

test_that("classifyPairs adds up the probabilities of all pairs", {
  res = classifyPairs(classifier=probtestclassifier, d.three)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c", "d"))
  # the two probabilities of a pair add up to 1 and there are 3 pairs
  expect_equal(as.vector(tapply(res$predictions$score, res$predictions$id, sum)), rep(3, 10))

  fold$id = 1:10
  preds = res$predictor(fold)
  expect_equal(unique(preds$id), 1:10)
  expect_equal(preds$algorithm, res$predictions$algorithm)
  expect_equal(preds$score, res$predictions$score)
})

test_that("classifyPairs works with probabilities and a combination function", {
  skip_if_not_installed("rpart")
  probs = lrn("classif.rpart", minsplit = 2, cp = 0, predict_type = "prob")
  res = classifyPairs(classifier=probs, prob.data, combine=probs)
  first = res$predictions[!duplicated(res$predictions$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 3))
  preds = res$predictor(prob.data$data)
  first = preds[!duplicated(preds$id),]
  expect_equal(as.character(first$algorithm), rep(c("a", "b", "c"), 9))
})

test_that("classifyPairs gives the votes to the right instances", {
  # 40 instances: a is fastest for x <= 21, b for x > 21, c is always slowest.
  # With 10 or more test instances, votes used to be summed by row name as
  # text ("1", "10", "2", ...) and so went to the wrong instances.
  x = 1:40
  feats = data.frame(id = x, x = x)
  perf = data.frame(id = x, a = ifelse(x <= 21, 1, 10), b = ifelse(x <= 21, 10, 1), c = 100)
  dd = input(feats, perf)
  dd$train = list(which(x %% 2 == 1))
  dd$test = list(which(x %% 2 == 0))
  attr(dd, "hasSplits") = TRUE
  truth = ifelse(x <= 21, "a", "b")

  res = classifyPairs(lrn("classif.rpart", minsplit = 2), dd)
  first = res$predictions[!duplicated(res$predictions$id), ]
  expect_equal(nrow(first), 20)
  expect_equal(as.character(first$algorithm), truth[first$id])

  preds = res$predictor(feats)
  first = preds[!duplicated(preds$id), ]
  expect_equal(as.character(first$algorithm), truth[first$id])
})
