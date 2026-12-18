# Each model type from input() to evaluation on one small data set. a is best
# (and b fails) on instances 1-12, b is best (and a fails) on 13-24; feature f
# tells them apart, so a model that learns anything does better than picking
# one algorithm for all instances (12 of 24 solved).
e2e.data = input(data.frame(id = 1:24, f = 1:24),
    data.frame(id = 1:24, a = rep(c(1, 10), each = 12), b = rep(c(10, 1), each = 12)),
    successes = data.frame(id = 1:24, a = rep(c(TRUE, FALSE), each = 12),
        b = rep(c(FALSE, TRUE), each = 12)))

# 3 folds of 8 test instances each
e2e.check = function(fun, learner, type) {
    set.seed(1)
    folds = cvFolds(e2e.data, nfolds = 3L)
    model = fun(learner, folds)

    expect_s3_class(model, "llama.model")
    expect_equal(attr(model, "type"), type)
    expect_true(attr(model, "hasPredictions"))

    # one prediction per instance and algorithm, from the fold it was tested in
    preds = model$predictions
    expect_equal(nrow(preds), 24 * 2)
    expect_setequal(preds$id, 1:24)
    expect_setequal(as.character(preds$algorithm), c("a", "b"))
    for(i in 1:3) {
        expect_setequal(preds$id[preds$iteration == i],
            folds$data$id[folds$test[[i]]])
    }

    # the metrics give one value per instance
    expect_length(parscores(folds, model), 24)
    expect_length(misclassificationPenalties(folds, model), 24)
    expect_length(successes(folds, model), 24)
    expect_gt(sum(successes(folds, model)), 12)

    # the predictor works on new data, without performances
    newdata = data.frame(id = 101:104, f = c(2, 5, 20, 23))
    p = model$predictor(newdata)
    expect_equal(nrow(p), 4 * 2)
    expect_setequal(p$id, 101:104)
}

test_that("classify works end to end", {
    e2e.check(classify, lrn("classif.rpart", minsplit = 2), "classify")
})

test_that("classifyPairs works end to end", {
    e2e.check(classifyPairs, lrn("classif.rpart", minsplit = 2), "classifyPairs")
})

test_that("regression works end to end", {
    e2e.check(regression, lrn("regr.rpart", minsplit = 2), "regression")
})

test_that("regressionPairs works end to end", {
    e2e.check(regressionPairs, lrn("regr.rpart", minsplit = 2), "regressionPairs")
})

test_that("cluster works end to end", {
    skip_if_not_installed("RWeka")
    e2e.check(cluster, lrn("clust.SimpleKMeans", N = 2), "cluster")
})

test_that("predictors error when a feature is missing", {
    set.seed(1)
    folds = cvFolds(e2e.data, nfolds = 3L)
    models = list(
        classify(lrn("classif.rpart"), folds),
        classifyPairs(lrn("classif.rpart"), folds),
        regression(lrn("regr.rpart"), folds),
        regressionPairs(lrn("regr.rpart"), folds))
    for(m in models) {
        expect_error(m$predictor(data.frame(id = 1:2)))
    }
})
