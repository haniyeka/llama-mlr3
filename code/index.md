# LLAMA: Leveraging Learning to Automatically Manage Algorithms

LLAMA is an R package for algorithm portfolios and selection. It does not
provide any machine learning algorithms itself, but the infrastructure to use
them in an algorithm selection context: there are functions to create the most
common types of algorithm selection models used in the literature, and to
evaluate them. The machine learning algorithms come from
[mlr3](https://mlr3.mlr-org.com).

## Installation

The development version, which uses mlr3, can be installed from GitHub.
mlr3extralearners, which has J48 and other Weka learners used in the
examples, is not on CRAN; install it too and load it with
`library(mlr3extralearners)` when you need those learners:

```r
install.packages("mlr3extralearners", repos = "https://mlr-org.r-universe.dev")
remotes::install_github("haniyeka/llama-mlr3", subdir = "code")
```

The version on CRAN (0.10.1) still uses mlr.

## Quick start

The performance data comes as two data frames, one with the features of the
problem instances and one with the performance of each algorithm on them,
linked by an ID column. `input` puts them into the structure LLAMA uses:

```r
library(llama)
data = input(read.csv("features.csv"), read.csv("times.csv"))
```

LLAMA comes with performance data of SAT solvers, which we use here:

```r
data(satsolvers)
folds = cvFolds(satsolvers)
```

This splits the instances into 10 folds for cross-validation. Now we train a
model that predicts the best algorithm for each instance with a random forest:

```r
model = classify(lrn("classif.ranger"), folds)
```

How good is it? We compare its average misclassification penalty to the
virtual best solver (always the best algorithm) and the single best solver
(the same algorithm for every instance):

```r
mean(misclassificationPenalties(satsolvers, vbs))
mean(misclassificationPenalties(folds, model))
mean(misclassificationPenalties(satsolvers, singleBest))
```

Instead of `classify`, the model can also be built with `classifyPairs`,
`regression`, `regressionPairs` or `cluster`, with any suitable mlr3 learner.
See the [reference](reference/index.html) for all functions.

## Citation

If you find LLAMA helpful, please cite the manual:

Lars Kotthoff (2013). LLAMA: Leveraging Learning to Automatically Manage
Algorithms. arXiv:1306.1031. <https://arxiv.org/abs/1306.1031>
