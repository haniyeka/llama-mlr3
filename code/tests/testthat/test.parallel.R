# Results must be reproducible with set.seed(), sequentially and in parallel.

withPlan = function(workers, expr) {
    old = if(workers == 1) { future::plan(future::sequential) } else { future::plan(future::multisession, workers = workers) }
    on.exit(future::plan(old))
    expr
}

test_that("futureMap uses the random numbers of a plain loop when sequential", {
    f = function(i) { runif(2) }
    set.seed(1)
    expected = lapply(1:3, f)
    set.seed(1)
    expect_equal(withPlan(1, futureMap(f, 1:3)), expected)
})

test_that("parallel runs are reproducible", {
    skip_on_cran()
    skip_if_not_installed("ranger")
    set.seed(1)
    data(satsolvers, envir = environment())
    data = cvFolds(satsolvers, nfolds = 2L)
    data$performance = data$performance[c(2, 6)]
    data$success = data$success[c(2, 6)]
    data$best = data$performance[apply(data$data[data$performance], 1, which.min)]
    classifier = lrn("classif.ranger", num.trees = 5, num.threads = 1)
    regressor = lrn("regr.ranger", num.trees = 5, num.threads = 1)
    design = data.frame(min.node.size = c(1, 50))

    models = list(
        classify = function() classify(classifier, data),
        classifyPairs = function() classifyPairs(classifier, data),
        regression = function() regression(regressor, data),
        regressionPairs = function() regressionPairs(regressor, data),
        cluster = function() cluster(lrn("clust.featureless"), data),
        tuneModel = function() tuneModel(data, classify, classifier, design, nfolds = 2L, quiet = TRUE))
    run = function(f) {
        set.seed(1)
        res = f()
        list(res$predictions, res$parvals)
    }
    first = withPlan(2, lapply(models, run))
    second = withPlan(2, lapply(models, run))
    for(m in names(models)) {
        expect_equal(second[[m]], first[[m]], info = m)
    }
    # no randomness: the same as sequential
    expect_equal(first$cluster, withPlan(1, run(models$cluster)))
})

test_that("building models does not attach future", {
    # it would hide llama's cluster()
    res = classify(testclassifier, d)
    expect_false("package:future" %in% search())
})
