# When one algorithm is the best on every training instance, the
# classification task has only one class. llama then trains a constant
# model that always predicts that algorithm, instead of the user's learner
# (many learners can't be trained on a single class).

# b is always the best (smallest), then c, then d
one = d
one$data$b = 0
one$data$c = 1
one$best = rep.int("b", 20)

one.three = d.three
one.three$data$b = 0
one.three$data$c = 1
one.three$data$d = 2
one.three$best = rep.int("b", 20)

test_that("classify works when one algorithm is always best", {
  res = classify(classifier = testclassifier, data = one)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  top = res$predictions[res$predictions$score == 1, ]
  expect_equal(as.character(top$algorithm), rep("b", 10))

  fold$id = 1:10
  preds = res$predictor(fold)
  expect_equal(preds$algorithm, res$predictions$algorithm)
})

test_that("classify with a combiner works when one algorithm is always best", {
  res = classify(classifier = list(testclassifier, testclassifier, .combine = testclassifier), data = one)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c"))
  top = res$predictions[res$predictions$score == 1, ]
  expect_equal(as.character(top$algorithm), rep("b", 10))
})

test_that("classifyPairs works when one algorithm of a pair always wins", {
  res = classifyPairs(classifier = idtestclassifier, data = one.three)
  expect_ranked_predictions(res$predictions, 11:20, c("b", "c", "d"))
  # b wins both of its pairs, c beats d
  for (i in 11:20) {
    p = res$predictions[res$predictions$id == i, ]
    expect_equal(as.character(p$algorithm), c("b", "c", "d"))
    expect_equal(p$score, c(2, 1, 0))
  }
})
