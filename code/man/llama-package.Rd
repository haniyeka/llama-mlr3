\name{llama-package}
\alias{llama-package}
\alias{llama}
\docType{package}
\title{
Leveraging Learning to Automatically Manage Algorithms
}
\description{
Leveraging Learning to Automatically Manage Algorithms provides functionality to
read and process performance data for algorithms, facilitate building models
that predict which algorithm to use in which scenario and ways of evaluating
them.
}
\details{
The package provides functions to read performance data, build performance
models that enable selection of algorithms (using external machine learning
functions) and evaluate those models.

Data is input using \code{input} and can then be used to learn
performance models. There are currently five main ways to create models.
Classification (\code{classify}) creates a single machine learning model
that predicts the algorithm to use as a label. Classification of pairs of
algorithms (\code{classifyPairs}) creates a classification model for each pair
of algorithms that predicts which one is better and aggregates these predictions
to determine the best overall algorithm. Clustering (\code{cluster}) clusters
the problems to solve and assigns the best algorithm to each cluster. Regression
(\code{regression}) trains a separate or single model (depending on the types of features available)
for all algorithms, predicts the performance on a problem independently and chooses the algorithm
with the best predicted performance. Regression of pairs of algorithms
(\code{regressionPairs}) is similar to \code{classifyPairs}, but predicts the
performance difference between each pair of algorithms. Similar to \code{regression}, 
\code{regressionPairs} can also build a single model for all pairs of algorithms, 
depending on the types of features available to the function. 

Various functions to split the data into training and test set(s) and to
evaluate the performance of the learned models are provided.

LLAMA uses the mlr3 package to access the implementation of machine learning
algorithms in R.

The model building functions use the \code{future} package to parallelize across
the data partitions (e.g. cross-validation folds), and \code{tuneModel} across
the parameter settings. By default, everything is run sequentially. After
\code{future::plan(future::multisession, workers = 2)}, models are built in
parallel in 2 separate R processes; \code{future::plan(future::sequential)} goes
back to the default. Do not attach the \code{future} package with
\code{library(future)} after LLAMA, as this hides LLAMA's \code{cluster}
function. Not all machine learning algorithms can be parallelized safely. For
those that are not thread safe, use \code{multisession}, which runs separate
processes.

To get the same results again, call \code{set.seed} before splitting the data and
before building each model. Parallel runs give the same results for any number of
workers from two. For learners that use random numbers, sequential and parallel
runs give different results; a plan with a single worker is run sequentially.
}
\author{
Lars Kotthoff, Bernd Bischl

contributions by Barry Hurley, Talal Rahwan, Damir Pulatov, Haniye Kashgarani, Joel Chambers

Maintainer: Lars Kotthoff <lk223@st-andrews.ac.uk>
}
\references{
Kotthoff, L. (2013)
LLAMA: Leveraging Learning to Automatically Manage Algorithms.
\emph{arXiv:1306.1031}.

Kotthoff, L. (2014)
Algorithm Selection for Combinatorial Search Problems: A survey.
\emph{AI Magazine}.
}
\keyword{ package }
\examples{
if(Sys.getenv("RUN_EXPENSIVE") == "true") {
library(mlr3extralearners) # J48 and other Weka learners
data(satsolvers)
folds = cvFolds(satsolvers)

model = classify(classifier=lrn("classif.J48"), data=folds)
# print the total number of successes
print(sum(successes(folds, model)))
# print the total misclassification penalty
print(sum(misclassificationPenalties(folds, model)))
# print the total PAR10 score
print(sum(parscores(folds, model)))

# number of total successes for virtual best solver for comparison
print(sum(successes(satsolvers, vbs, addCosts = FALSE)))

# print predictions on the entire data set
print(model$predictor(subset(satsolvers$data, TRUE, satsolvers$features)))

# train a regression model
model = regression(regressor=lrn("regr.lm"), data=folds)
# print the total number of successes
print(sum(successes(folds, model)))
}
}

