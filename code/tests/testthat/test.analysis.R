test_that("contributions returns contributions", {
    d = list(data=data.frame(a=c(1,2,3), b=c(4,2,1)), performance=c("a", "b"), minimize=TRUE)
    class(d) = "llama.data"
    cs = contributions(d)
    expect_equal(cs[[1]], -1.5)
    expect_equal(cs[[2]], -2.5)
})

test_that("contributions respects minimize", {
    d = list(data=data.frame(a=c(1,2,3), b=c(4,2,1)), performance=c("a", "b"), minimize=FALSE)
    class(d) = "llama.data"
    cs = contributions(d)
    expect_equal(cs[[1]], 4)
    expect_equal(cs[[2]], 5)
})

test_that("contributions match a small example worked out by hand", {
    # a is better on instance 1, b on instance 2, c is in the middle on both.
    # Coalition values (sum over instances of the best in the coalition):
    # a, b, c: 6; ab: 2; ac, bc: 4; abc: 2. c adds nothing once a and b are
    # in the portfolio, so its contribution is lower. The differences do not
    # depend on whether a constant is deducted from the coalition values.
    d = list(data=data.frame(a=c(1, 5), b=c(5, 1), c=c(3, 3)),
        performance=c("a", "b", "c"), minimize=TRUE)
    class(d) = "llama.data"
    cs = contributions(d)
    expect_named(cs, c("a", "b", "c"))
    expect_equal(cs[["a"]], cs[["b"]])
    expect_equal(cs[["a"]] - cs[["c"]], 1)

    # the same with maximization: a, b, c: 6; ab: 10; ac, bc: 8; abc: 10
    d$minimize = FALSE
    cs = contributions(d)
    expect_equal(cs[["a"]], cs[["b"]])
    expect_equal(cs[["a"]] - cs[["c"]], 1)
})

test_that("contributions raises error if no data given", {
    expect_error(contributions(), "Need data to determine contributions!")
})

test_that("loading llama does not start Java", {
    # Java is started by contributions() only: if it starts earlier, Weka
    # add-on packages such as XMeans (clust.xmeans) can't be loaded
    skip_on_cran()
    out = system2(file.path(R.home("bin"), "Rscript"),
        c("-e", shQuote("suppressMessages(library(llama)); cat(rJava:::.jniInitialized)")),
        stdout = TRUE)
    expect_equal(tail(out, 1), "FALSE")
})

test_that("Weka add-ons still work after contributions()", {
    # contributions() lets RWeka start Java, which XMeans needs
    skip_on_cran()
    skip_if_not_installed("RWeka")
    code = paste(
        "suppressMessages(library(llama))",
        "d = list(data=data.frame(a=c(1,2,3), b=c(4,2,1)), performance=c('a', 'b'), minimize=TRUE)",
        "class(d) = 'llama.data'",
        "invisible(contributions(d))",
        "cat('RWeka', 'RWeka' %in% loadedNamespaces(), '\\n')",
        "has.xmeans = tryCatch({ RWeka::WPM('load-package', 'XMeans'); TRUE }, error = function(e) FALSE)",
        "if(has.xmeans) {",
        "  n = tryCatch(length(unique(lrn('clust.xmeans')$train(as_task_clust(data.frame(x = c(1:10, 101:110))))$assignments)),",
        "    error = function(e) 'error')",
        "  cat('xmeans', n, '\\n')",
        "}", sep = "\n")
    out = system2(file.path(R.home("bin"), "Rscript"), c("-e", shQuote(code)), stdout = TRUE, stderr = TRUE)
    expect_true("RWeka TRUE " %in% out)
    if(any(grepl("^xmeans", out))) {
        expect_true("xmeans 2 " %in% out)
    }
})
