test_that("cvFolds splits", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=rep.int(0, 10))
    class(d) = "llama.data"

    dfs = cvFolds(d)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 9))
    expect_true(all(sapply(dfs$test, length) == 1))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 20))
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 18))
    expect_true(all(sapply(dfs$test, length) == 2))
})

test_that("cvFolds complains when there's not enough data", {
    d = list(data=data.frame(a=rep.int(0, 5)), best=rep.int(0, 5))
    class(d) = "llama.data"

    expect_error(cvFolds(d), "Requested 10 folds, but cannot produce this many.")
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 10), f=rep.int(1, 10), algo=rep(c("a1", "a2"), 5)), 
                             id=rep.int(1:5, rep.int(2, 5))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 10))
    class(d.algo) = "llama.data"
    
    expect_error(cvFolds(d.algo), "Requested 10 folds, but cannot produce this many.")
})

test_that("cvFolds splits with best list", {
    d = list(data=data.frame(a=rep.int(0, 10)))
    d$best = list(0, 0, 0, c(0,1), 0, 0, c(0,1), 0, 0, 0)
    class(d) = "llama.data"

    dfs = cvFolds(d, nfolds=2L)
    expect_equal(length(dfs$train), 2)
    expect_equal(length(dfs$test), 2)
    expect_true(all(sapply(dfs$train, length) == 5))
    expect_true(all(sapply(dfs$test, length) == 5))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 20))
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo, nfolds=2L)
    expect_equal(length(dfs$train), 2)
    expect_equal(length(dfs$test), 2)
    expect_true(all(sapply(dfs$train, length) == 10))
    expect_true(all(sapply(dfs$test, length) == 10))
})

test_that("cvFolds allows to specify number of folds", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=rep.int(0, 10))
    class(d) = "llama.data"

    dfs = cvFolds(d, nfolds=2L)
    expect_equal(length(dfs$train), 2)
    expect_equal(length(dfs$test), 2)
    expect_true(all(sapply(dfs$train, length) == 5))
    expect_true(all(sapply(dfs$test, length) == 5))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 20))
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo, nfolds=2L)
    expect_equal(length(dfs$train), 2)
    expect_equal(length(dfs$test), 2)
    expect_true(all(sapply(dfs$train, length) == 10))
    expect_true(all(sapply(dfs$test, length) == 10))
})

test_that("cvFolds allows -1 for leave-one-out", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=rep.int(0, 10))
    class(d) = "llama.data"

    dfs = cvFolds(d, nfolds=-1L)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 9))
    expect_true(all(sapply(dfs$test, length) == 1))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 20))
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo, nfolds=-1L)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 18))
    expect_true(all(sapply(dfs$test, length) == 2))
})

test_that("cvFolds stratifies", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=c(rep.int(0, 5), rep.int(1, 5)))
    class(d) = "llama.data"

    dfs = cvFolds(d, nfolds=5L, T)
    expect_equal(length(dfs$train), 5)
    expect_equal(length(dfs$test), 5)
    expect_true(all(sapply(dfs$train, length) == 8))
    expect_true(all(sapply(dfs$test, length) == 2))

    expect_true(all(sapply(dfs$train, function(x) { sum(d$best[x]==0) }) == 4))
    expect_true(all(sapply(dfs$train, function(x) { sum(d$best[x]==1) }) == 4))
    expect_true(all(sapply(dfs$test, function(x) { sum(d$best[x]==0) }) == 1))
    expect_true(all(sapply(dfs$test, function(x) { sum(d$best[x]==1) }) == 1))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=c(rep.int("a1", 10), rep.int("a2", 10)))
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo, nfolds=5L, T)
    expect_equal(length(dfs$train), 5)
    expect_equal(length(dfs$test), 5)
    expect_true(all(sapply(dfs$train, length) == 16))
    expect_true(all(sapply(dfs$test, length) == 4))
    
    expect_true(all(sapply(dfs$train, function(x) { sum(d.algo$best[x]=="a1") }) == 8))
    expect_true(all(sapply(dfs$train, function(x) { sum(d.algo$best[x]=="a2") }) == 8))
    expect_true(all(sapply(dfs$test, function(x) { sum(d.algo$best[x]=="a1") }) == 2))
    expect_true(all(sapply(dfs$test, function(x) { sum(d.algo$best[x]=="a2") }) == 2))
})

test_that("cvFolds replaces existing splits", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=rep.int(0, 10), train=1, test=2)
    class(d) = "llama.data"

    dfs = cvFolds(d)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 9))
    expect_true(all(sapply(dfs$test, length) == 1))
    
    # same test with algorithm features
    d.algo = list(data=cbind(data.frame(p=rep.int(0, 20), f=rep.int(1, 20), algo=rep(c("a1", "a2"), 10)), 
                             id=rep.int(1:10, rep.int(2, 10))),
                  algorithmFeatures=c("f"),
                  algorithmNames=c("a1", "a2"),
                  ids=c("id"),
                  algos=c("algo"),
                  best=rep.int("a1", 20),
                  train=1,
                  test=2)
    class(d.algo) = "llama.data"
    
    dfs = cvFolds(d.algo)
    expect_equal(length(dfs$train), 10)
    expect_equal(length(dfs$test), 10)
    expect_true(all(sapply(dfs$train, length) == 18))
    expect_true(all(sapply(dfs$test, length) == 2))
})

test_that("cvFolds class and attributes", {
    d = list(data=data.frame(a=rep.int(0, 10)), best=rep.int(0, 10))
    class(d) = "llama.data"

    dfs = cvFolds(d)
    expect_equal(class(dfs), "llama.data")
    expect_true(attr(dfs, "hasSplits"))
})


test_that("cvFolds keeps the rows of an instance together with algorithm features", {
    folds = cvFolds(d.algo, nfolds = 5L)
    ids = d.algo$data$id
    for(i in 1:5) {
        # no instance in both train and test, and all its rows in one of them
        expect_length(intersect(ids[folds$train[[i]]], ids[folds$test[[i]]]), 0)
        expect_setequal(c(folds$train[[i]], folds$test[[i]]), 1:nrow(d.algo$data))
    }
    # each instance is in exactly one test set
    testids = unlist(lapply(folds$test, function(x) unique(ids[x])))
    expect_setequal(testids, unique(ids))
    expect_length(testids, length(unique(ids)))
})

test_that("cvFolds leave-one-out with algorithm features has one fold per instance", {
    folds = cvFolds(d.algo, nfolds = -1L)
    expect_length(folds$test, length(unique(d.algo$data$id)))
    for(x in folds$test) {
        expect_length(unique(d.algo$data$id[x]), 1)
        expect_length(x, length(d.algo$algorithmNames))
    }
})
