plot.features = data.frame(id = 1:6, f = c(1, 2, 3, 4, 5, 6))
# a is best on instances 1-3, b on 4-6; a has the lower total (single best)
plot.perfs = data.frame(id = 1:6, a = c(1, 2, 3, 4, 5, 6), b = c(7, 6, 5, 4, 3, 2))
plot.succs = data.frame(id = 1:6, a = TRUE, b = TRUE)
plot.data = input(plot.features, plot.perfs, successes = plot.succs)

test_that("perfScatterPlot plots one point per instance, x and y from the two models", {
    p = perfScatterPlot(parscores, vbs, singleBest, plot.data)
    expect_s3_class(p, "ggplot")

    points = ggplot2::layer_data(p, 2)
    expect_equal(nrow(points), 6)
    # instances are in id order
    expect_equal(points$x, c(1, 2, 3, 4, 3, 2))
    expect_equal(points$y, c(1, 2, 3, 4, 5, 6))
})

test_that("perfScatterPlot uses the test sets when there are splits", {
    # parscores runs singleBest on the test set only, where b is the single
    # best
    folds = plot.data
    folds$train = list(c(1, 2, 4, 5))
    folds$test = list(c(3, 6))
    attr(folds, "hasSplits") = TRUE

    p = perfScatterPlot(parscores, vbs, singleBest, folds)
    points = ggplot2::layer_data(p, 2)
    expect_equal(nrow(points), 2)
    expect_equal(points$x, c(3, 2))
    expect_equal(points$y, c(5, 2))
})

test_that("perfScatterPlot passes extra columns to pargs", {
    edata = plot.data
    edata$extra = c("foo")
    edata$data$foo = c(1, 1, 1, 2, 2, 2)
    p = perfScatterPlot(parscores, vbs, singleBest, edata,
        pargs = ggplot2::aes(colour = foo))
    points = ggplot2::layer_data(p, 2)
    expect_equal(length(unique(points$colour)), 2)
})

test_that("perfScatterPlot errors without metric, models, data or common ids", {
    expect_error(perfScatterPlot(NULL, vbs, singleBest, plot.data),
        "Need evaluation metric for plotting!", fixed = TRUE)
    expect_error(perfScatterPlot(parscores, NULL, singleBest, plot.data),
        "Need models to plot performances!", fixed = TRUE)
    expect_error(perfScatterPlot(parscores, vbs, NULL, plot.data),
        "Need models to plot performances!", fixed = TRUE)
    expect_error(perfScatterPlot(parscores, vbs, singleBest, NULL),
        "Need data to plot performances!", fixed = TRUE)

    other = plot.data
    other$ids = c("otherid")
    expect_error(perfScatterPlot(parscores, vbs, singleBest, plot.data, other),
        "Cannot match up the two data frames!", fixed = TRUE)
})
