print.llama.data <-
function(x, ...) {
  if(is.null(x$algorithmFeatures)) {
    cat(
      nrow(x$data), " instances\n",
      length(x$performance), " algorithms\n",
      "ID columns: ", paste(x$ids, collapse=", "), "\n",
      "Instance Features: ", paste(x$features, collapse=", "), "\n",
      "Performances: ", paste(x$performance, collapse=", "), "\n",
      "Successes: ", paste(x$success, collapse=", "), "\n",
      "Cost groups: ", printList(x$costGroups), "\n",
      "Extra: ", paste(x$extra, collapse=", "), "\n",
      "Minimize: ", x$minimize, "\n",
      "Has splits: ", attr(x, "hasSplits"), "\n",
      sep = "")
  } else {
    cat(
      nrow(unique(x$data[x$ids])), " instances\n",
			length(x$algorithmNames), " algorithms\n",
      "ID columns: ", paste(x$ids, collapse=", "), "\n",
      "Algorithm columns: ", paste(x$algos, collapse=", "), "\n",
      "Instance Features: ", paste(x$features, collapse=", "), "\n",
      "Algorithm Features: ", paste(x$algorithmFeatures, collapse=", "), "\n",
      "Performances: ", paste(x$performance, collapse=", "), "\n",
      "Successes: ", paste(x$success, collapse=", "), "\n",
      "Cost groups: ", printList(x$costGroups), "\n",
      "Extra: ", paste(x$extra, collapse=", "), "\n",
      "Minimize: ", x$minimize, "\n",
      "Has splits: ", attr(x, "hasSplits"), "\n",
      sep = "")
  }
}

print.llama.model <-
function(x, ...) {
    cat(
      "Type: ", attr(x, "type"), "\n",
      "Has predictions: ", attr(x, "hasPredictions"), "\n",
      "Add costs: ", attr(x, "addCosts"), "\n",
      # predictors and baselines such as vbs are functions, without parvals
      "Tuned: ", (!is.function(x) && length(x$parvals) > 0), "\n",
      sep = "")
}

printList <-
function(l) {
    paste(sapply(names(l), function(x) {
        paste(x, " = [", paste(l[[x]], collapse=", "), "]", sep="")
    }), collapse="")
}

skip.expensive <-
function() {
    cond = structure(list(message = "Skipping expensive run."), class = c("skip", "condition"))
    if(Sys.getenv("RUN_EXPENSIVE") != "true") stop(cond)
}

# Predictions of the base models (one column each) as columns X1, X2, ... for
# a combiner. data.frame() alone names a single column after the variable, so
# the names in training and prediction would differ.
combinerColumns <-
function(predictions) {
    colnames(predictions) = paste0("X", seq_len(ncol(predictions)))
    data.frame(predictions)
}

# Apply fun to each element of x, in parallel if the user set a future::plan()
# with at least two workers. Without one, use lapply so that the random numbers
# (and the results) are those of a plain loop; future_lapply would change them.
futureMap <-
function(fun, x) {
    if(nbrOfWorkers() == 1) {
        lapply(x, fun)
    } else {
        future_lapply(x, fun, future.seed = TRUE)
    }
}
