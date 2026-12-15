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
