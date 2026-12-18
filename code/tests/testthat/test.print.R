test_that("print.llama.data shows the data", {
    out = capture.output(print(d))
    expect_equal(out, c(
        "20 instances",
        "2 algorithms",
        "ID columns: id",
        "Instance Features: a",
        "Performances: b, c",
        "Successes: ",
        "Cost groups: ",
        "Extra: ",
        "Minimize: TRUE",
        "Has splits: TRUE"))
})

test_that("print.llama.data shows algorithm features", {
    out = capture.output(print(d.algo))
    expect_equal(out, c(
        "20 instances",
        "2 algorithms",
        "ID columns: id",
        "Algorithm columns: algo",
        "Instance Features: a",
        "Algorithm Features: f",
        "Performances: p",
        "Successes: ",
        "Cost groups: ",
        "Extra: ",
        "Minimize: TRUE",
        "Has splits: TRUE"))
})

test_that("print.llama.data shows cost groups", {
    dc = d
    dc$costGroups = list(g1 = c("x", "y"), g2 = c("z"))
    out = capture.output(print(dc))
    expect_true("Cost groups: g1 = [x, y]g2 = [z]" %in% out)
})

test_that("print.llama.model shows the model", {
    model = classify(testclassifier, d)
    expect_equal(capture.output(print(model)), c(
        "Type: classify",
        "Has predictions: TRUE",
        "Add costs: TRUE",
        "Tuned: FALSE"))
})

test_that("print.llama.model works for predictors and baseline models", {
    model = classify(testclassifier, d)
    expect_equal(capture.output(print(model$predictor)), c(
        "Type: classify",
        "Has predictions: FALSE",
        "Add costs: TRUE",
        "Tuned: FALSE"))
    expect_equal(capture.output(print(vbs)), c(
        "Type: virtual best",
        "Has predictions: FALSE",
        "Add costs: FALSE",
        "Tuned: FALSE"))
})
