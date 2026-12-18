test_that("tuneModel tunes", {
    skip_if_not_installed("ranger")
    ps = paradox::ps(num.trees = paradox::p_int(lower = 1, upper = 20))
    design = as.data.frame(paradox::generate_design_random(ps, 10)$data)
    res = tuneModel(ldf = d, llama.fun = classify, learner = tuningtestclassifier, design = design, metric = misclassificationPenalties, nfolds = 2L, quiet = TRUE)

    expect_equal(class(res), "llama.model")
    expect_equal(attr(res, "type"), "classify")

    expect_equal(dim(res$predictions), c(20, 4))
    expect_true(res$parvals$num.trees >= 1 && res$parvals$num.trees <= 20)
    expect_true(all(sapply(res$inner.parvals, function(x) (x$num.trees >= 1 && x$num.trees <= 20))))
})

# a is best on instances 1-12 (b fails there), b on 13-24 (a fails there),
# and feature f tells them apart.
# With cp = 0 rpart learns this; with cp = 1 it does not split and predicts
# one algorithm for everything.
tune.data = input(data.frame(id = 1:24, f = 1:24),
    data.frame(id = 1:24, a = rep(c(1, 10), each = 12), b = rep(c(10, 1), each = 12)),
    successes = data.frame(id = 1:24, a = rep(c(TRUE, FALSE), each = 12),
        b = rep(c(FALSE, TRUE), each = 12)))
tune.design = data.frame(cp = c(1, 0))

test_that("tuneModel picks the best parameter values", {
    set.seed(1)
    learner = lrn("classif.rpart", minsplit = 2)
    res = tuneModel(tune.data, classify, learner, tune.design,
        misclassificationPenalties, nfolds = 2L, quiet = TRUE)

    expect_equal(res$parvals$cp, 0)
    expect_true(all(sapply(res$inner.parvals, function(x) x$cp) == 0))
    # the learner that was passed in is not changed
    expect_equal(learner$param_set$values$cp, NULL)
})

test_that("tuneModel maximizes metrics that are maximized", {
    set.seed(1)
    res = tuneModel(tune.data, classify, lrn("classif.rpart", minsplit = 2),
        tune.design, successes, nfolds = 2L, quiet = TRUE)
    expect_equal(res$parvals$cp, 0)
})

test_that("tuneModel tunes regression models", {
    set.seed(1)
    res = tuneModel(tune.data, regression, lrn("regr.rpart", minsplit = 2),
        tune.design, parscores, nfolds = 2L, quiet = TRUE)
    expect_equal(attr(res, "type"), "regression")
    expect_equal(res$parvals$cp, 0)
})

test_that("tuneModel uses existing splits as outer folds", {
    set.seed(1)
    folds = cvFolds(tune.data, nfolds = 3L)
    res = tuneModel(folds, classify, lrn("classif.rpart", minsplit = 2),
        tune.design, misclassificationPenalties, nfolds = 2L, quiet = TRUE)
    expect_length(res$inner.parvals, 3)
    expect_setequal(unique(res$predictions$iteration), 1:3)
    # one prediction per instance and algorithm
    expect_equal(nrow(res$predictions), 24 * 2)
})

test_that("tuneModel works with a paradox design over several parameters", {
    set.seed(1)
    ps = paradox::ps(cp = paradox::p_dbl(lower = 0, upper = 1),
        minsplit = paradox::p_int(lower = 2, upper = 4))
    design = as.data.frame(paradox::generate_design_grid(ps, resolution = 2)$data)
    res = tuneModel(tune.data, classify, lrn("classif.rpart"), design,
        misclassificationPenalties, nfolds = 2L, quiet = TRUE)
    expect_setequal(names(res$parvals), c("cp", "minsplit"))
    expect_equal(res$parvals$cp, 0)
    # the predictor gives one row per instance and algorithm
    expect_equal(nrow(res$predictor(tune.data$data[c("id", "f")])), 24 * 2)
})

test_that("tuneModel reports progress unless quiet", {
    set.seed(1)
    expect_message(tuneModel(tune.data, classify, lrn("classif.rpart", minsplit = 2),
        tune.design, misclassificationPenalties, nfolds = 2L, quiet = FALSE),
        "Best: [cp = 0]", fixed = TRUE)
})

test_that("tuneModel checks its arguments", {
    learner = lrn("classif.rpart")
    expect_error(tuneModel(tune.data$data, classify, learner, tune.design))
    expect_error(tuneModel(tune.data, function(...) NULL, learner, tune.design))
    expect_error(tuneModel(tune.data, classify, "classif.rpart", tune.design))
    expect_error(tuneModel(tune.data, classify, learner, list(cp = 0)))
    expect_error(tuneModel(tune.data, classify, learner, tune.design, metric = mean))
})
