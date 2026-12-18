test_that("imputeCensored raises error without data", {
    expect_error(imputeCensored())
})

test_that("imputeCensored leaves successes alone", {
    data = data.frame(a=rep.int(0, 10), foo=rep.int(0, 10), bar=rep.int(T, 10))
    d = list(data=data, features=c("a"), performance=c("foo"), success=c("bar"), best=rep.int("b", 10))
    class(d) = "llama.data"
    res = imputeCensored(d, testregressor)
    expect_identical(res$data, res$original_data)
    
    # same test with algorithm features
    data.algo = data.frame(a=rep.int(0, 10), p=rep.int(0, 10), s=rep.int(T, 10), algo=rep.int("foo", 10), 
                           f=rep.int(1, 10))
    d.algo = list(data=data.algo, features=c("a"), performance=c("p"), success=c("s"), best=rep.int("b", 10), 
             algos=c("algo"), algorithmFeatures=c("f"))
    class(d.algo) = "llama.data"
    res.algo = imputeCensored(d.algo, algotestregressor)
    expect_identical(res.algo$data, res.algo$original_data)
})

test_that("imputeCensored fails with no non-censored values", {
    data = data.frame(a=rep.int(0, 10), foo=rep.int(0, 10), bar=rep.int(F, 10))
    d = list(data=data, features=c("a"), performance=c("foo"), success=c("bar"), best=rep.int("b", 10))
    class(d) = "llama.data"
    expect_error(imputeCensored(d, testregressor), "Cannot impute for foo, no non-censored values!", fixed = TRUE)
    
    # same test with algorithm features
    data.algo = data.frame(a=rep.int(0, 10), p=rep.int(0, 10), s=rep.int(F, 10), algo=rep.int("foo", 10), 
                           f=rep.int(1, 10))
    d.algo = list(data=data.algo, features=c("a"), performance=c("p"), success=c("s"), best=rep.int("b", 10), 
                  algos=c("algo"), algorithmFeatures=c("f"))
    class(d.algo) = "llama.data"
    expect_error(imputeCensored(d.algo, algotestregressor), "Cannot impute for p, no non-censored values!", fixed = TRUE)
})

test_that("imputeCensored makes everything successes", {
    data = data.frame(a=rep.int(0, 10), foo=rep.int(0, 10), bar=c(rep.int(T, 5), rep.int(F, 5)))
    d = list(data=data, features=c("a"), performance=c("foo"), success=c("bar"), best=rep.int("b", 10))
    class(d) = "llama.data"
    res = imputeCensored(d, testregressor)
    expect_false(all(res$original_data$bar))
    expect_true(all(res$data$bar))
    
    # same test with algorithm features
    data.algo = data.frame(a=rep.int(0, 10), p=rep.int(0, 10), s=c(rep.int(T, 5), rep.int(F, 5)), algo=rep.int("foo", 10), 
                           f=rep.int(1, 10))
    d.algo = list(data=data.algo, features=c("a"), performance=c("p"), success=c("s"), best=rep.int("b", 10), 
                  algos=c("algo"), algorithmFeatures=c("f"))
    class(d.algo) = "llama.data"
    res.algo = imputeCensored(d.algo, testregressor)
    expect_false(all(res.algo$original_data$s))
    expect_true(all(res.algo$data$s))
})

test_that("imputeCensored imputes non-successes", {
    data = data.frame(a=rep.int(0, 10), foo=rep.int(0, 10), bar=c(rep.int(T, 5), rep.int(F, 5)))
    d = list(data=data, features=c("a"), performance=c("foo"), success=c("bar"), best=rep.int("b", 10))
    class(d) = "llama.data"
    res = imputeCensored(d, footestregressor)
    expect_identical(res$data$foo[1:5], res$original_data$foo[1:5])
    expect_true(all(res$data$foo[6:10] == 0))
    
    # same test with algorithm features
    data.algo = data.frame(a=rep.int(0, 10), p=rep.int(0, 10), s=c(rep.int(T, 5), rep.int(F, 5)), algo=rep.int("foo", 10), 
                           f=rep.int(1, 10))
    d.algo = list(data=data.algo, features=c("a"), performance=c("p"), success=c("s"), best=rep.int("b", 10), 
                  algos=c("algo"), algorithmFeatures=c("f"))
    class(d.algo) = "llama.data"
    res.algo = imputeCensored(d.algo, footestregressor)
    expect_identical(res.algo$data$p[1:5], res.algo$original_data$p[1:5])
    expect_true(all(res.algo$data$p[6:10] == 0))
})

test_that("imputeCensored works with its default learner", {
    data = data.frame(a=1:10, foo=c(1:5, rep.int(5, 5)), bar=c(rep.int(T, 5), rep.int(F, 5)))
    d = list(data=data, features=c("a"), performance=c("foo"), success=c("bar"), best=rep.int("foo", 10))
    class(d) = "llama.data"
    res = imputeCensored(d)
    expect_equal(res$data$foo[6:10], 6:10)
    expect_true(all(res$data$bar))
})

impute.data = input(data.frame(id = 1:6, f = 1:6),
    data.frame(id = 1:6, a = c(2, 4, 6, 8, 10, 3), b = c(1, 1, 1, 1, 1, 1)),
    successes = data.frame(id = 1:6, a = c(TRUE, TRUE, TRUE, TRUE, TRUE, FALSE), b = TRUE))

test_that("imputeCensored checks its arguments", {
    expect_error(imputeCensored(impute.data, "regr.lm"),
        "Need regressor to impute values!", fixed = TRUE)
    nosucc = impute.data
    nosucc$success = NULL
    expect_error(imputeCensored(nosucc),
        "Need successes to impute censored values!", fixed = TRUE)
    expect_error(imputeCensored(impute.data, epsilon = 0),
        "Epsilon must be > 0!", fixed = TRUE)
})

test_that("imputeCensored keeps the original data and imputes only censored values", {
    res = imputeCensored(impute.data)
    expect_equal(res$original_data, impute.data$data)
    # a = 2 * f on the solved instances, so regr.lm imputes 12 for instance 6
    expect_equal(res$data$a, c(2, 4, 6, 8, 10, 12))
    expect_equal(res$data$b, impute.data$data$b)
    expect_true(all(res$data$a_success))
})

test_that("imputeCensored warns when it does not converge", {
    # the first imputation (12) is far from the censored value (3), so one
    # iteration is not enough with a small epsilon
    expect_warning(imputeCensored(impute.data, epsilon = 1e-10, maxit = 1),
        "Did not reach convergence within 1 iterations for a.", fixed = TRUE)
})
