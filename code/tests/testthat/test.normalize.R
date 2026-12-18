test_that("normalize normalizes", {
    normalized = normalize(data.frame(a = 1:10, b = 11:20))

    expect_equal(min(normalized$features$a), -1)
    expect_equal(max(normalized$features$a), 1)
    expect_equal(median(normalized$features$a), 0)
    expect_equal(min(normalized$features$b), -1)
    expect_equal(max(normalized$features$b), 1)
    expect_equal(median(normalized$features$b), 0)
})

test_that("normalize returns metadata", {
    normalized = normalize(data.frame(a = 1:10, b = 11:20))

    expect_equal(as.vector(normalized$meta$minValues), c(1, 11))
    expect_equal(as.vector(normalized$meta$maxValues), c(10, 20))
})

test_that("normalize takes metadata", {
    normalized = normalize(data.frame(a = 1:10, b = 11:20),
        list(minValues=data.frame(a=0, b=0), maxValues=data.frame(a=50, b=50)))

    expect_equal(min(normalized$features$a), -0.96)
    expect_equal(max(normalized$features$a), -0.6)
    expect_equal(median(normalized$features$a), -0.78)
    expect_equal(min(normalized$features$b), -0.56)
    expect_equal(max(normalized$features$b), -0.2)
    expect_equal(median(normalized$features$b), -0.38)
})

test_that("normalize sets constant features to 0", {
    normalized = normalize(data.frame(a = 1:10, b = rep.int(5, 10)))
    expect_equal(normalized$features$b, rep.int(0, 10))
    expect_false(any(is.nan(normalized$features$b)))
    expect_equal(range(normalized$features$a), c(-1, 1))
})

test_that("normalize ignores and keeps NA", {
    normalized = normalize(data.frame(a = c(1, NA, 3, 5)))
    expect_equal(as.vector(normalized$meta$minValues), 1)
    expect_equal(as.vector(normalized$meta$maxValues), 5)
    expect_equal(normalized$features$a, c(-1, NA, 0, 1))
})

test_that("normalize applies training metadata to new data", {
    train = normalize(data.frame(a = c(0, 10), b = c(5, 5)))
    test = normalize(data.frame(a = c(-10, 5, 20), b = c(1, 5, 9)), train$meta)
    # values outside the training range go outside [-1, 1]
    expect_equal(test$features$a, c(-3, 0, 3))
    # constant in training: 0 for all new values
    expect_equal(test$features$b, c(0, 0, 0))
    expect_equal(test$meta, train$meta)
})
