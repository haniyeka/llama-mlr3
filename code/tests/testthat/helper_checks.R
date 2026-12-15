# The mock learners are mlr3's featureless learner. When algorithms are tied
# in the training data it picks one of them at random (sample()), and the
# order the tied labels are in is an mlr3 detail. So the tests don't
# hard-code which algorithm was picked; they check the shape of llama's
# predictions instead.

# Every instance in `ids` gets every algorithm exactly once, ranked by score
# (highest first).
expect_ranked_predictions = function(preds, ids, algorithms) {
  expect_equal(unique(preds$id), ids)
  expect_s3_class(preds$algorithm, "factor")
  for (i in ids) {
    p = preds[preds$id == i, ]
    expect_equal(nrow(p), length(algorithms))
    expect_setequal(as.character(p$algorithm), algorithms)
    expect_false(is.unsorted(rev(p$score)))
  }
}
