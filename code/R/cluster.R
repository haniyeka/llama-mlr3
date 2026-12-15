cluster <-
function(clusterer=NULL, data=NULL, bestBy="performance", pre=function(x, y=NULL) { list(features=x) }, save.models=NA) {
    if(!testClass(clusterer, "Learner") && !testList(clusterer, types="Learner")) {
        stop("Need clusterer or list of clusterers!")
    }
    assertClass(data, "llama.data")
    hs = attr(data, "hasSplits")
    if(is.null(hs) || hs != TRUE) {
        stop("Need data with train/test split!")
    }
    if(testClass(clusterer, "Learner")) { clusterer = list(clusterer) }
    combinator = "majority"
    if(!is.null(clusterer$.combine)) {
        combinator = clusterer$.combine
        clusterer = clusterer[-which(names(clusterer) == ".combine")]
    }

    if(bestBy == "performance") {
        innerbest = function(ss) { sort(sapply(data$performance, function(x) { mean(ss[,x]) }), decreasing=!data$minimize) }
    } else if(bestBy == "count") {
        innerbest = function(ss) { sort(table(data$best[as.integer(rownames(ss))]), decreasing=T) }
    } else if(bestBy == "successes") {
        if(is.null(data$success)) {
            stop("Need successes to determine best by successes!")
        }
        innerbest = function(ss) { setNames(sort(sapply(data$success, function(x) { colMeans(ss[x])[1] }), decreasing=T), data$performance) }
    } else {
      stop(paste("Unknown bestBy: ", bestBy, sep=""))
    }
    
    worstScore = if(data$minimize) { Inf } else { -Inf }
    bestfun = function(ss) { setNames(data.frame(as.table(innerbest(ss))), predNames) }
    # the scores are mean performances, counts, or success rates
    bestIsHighest = bestBy != "performance" || !data$minimize
    # the best algorithm as its position in data$performance, the input for a
    # combiner; the factor levels differ between clusters and can't be used
    bestcode = function(best) { match(as.character(best[1,1]), data$performance) }
    
    i = 1 # prevent warning when checking package
    predictions = rbind.fill(parallelMap(function(i) {
      trf = pre(data$data[data$train[[i]],][data$features])
      tsf = pre(data$data[data$test[[i]],][data$features], trf$meta)
      ids = data$data[data$test[[i]],][data$ids]
      
      trainpredictions = matrix(nrow=nrow(trf$features), ncol=length(clusterer))
      ensemblepredictions = list()
      for(j in 1:length(clusterer)) {
        task = TaskClust$new(id="clustering", backend = trf$features)
        model = clusterer[[j]]$clone(deep = TRUE)$train(task=task)
        if(!is.na(save.models)) {
          saveRDS(list(model=model, train.data=task, test.data=tsf$features), file = paste(save.models, clusterer[[j]]$id, i, "rds", sep="."))
        }
        trainclusters = model$predict_newdata(newdata=trf$features)$partition
        if(all(is.na(trainclusters))) {
          best = bestfun(data$data[data$train[[i]],])
        } else {
          best = by(data$data[data$train[[i]],], trainclusters, bestfun)
        }
        if(inherits(combinator, "Learner")) { # only do this if we need it
          trainpredictions[,j] = sapply(model$predict_newdata(newdata=trf$features)$partition,
                                        function(x) {
                                          if(is.na(x)) {
                                            NA_integer_
                                          } else {
                                            bestcode(best[[which(names(best)==x)]])
                                          }
                                        })
        }
        preds = model$predict_newdata(newdata=tsf$features)$partition
        ensemblepredictions[[j]] = list()
        for(k in 1:length(preds)) {
          x = preds[k]
          if(is.na(x)) {
            ensemblepredictions[[j]][[k]] = data.frame(algorithm = factor(NA), score = worstScore)
          } else {
            ensemblepredictions[[j]][[k]] = best[[which(names(best)==x)]]
          }
        }
      }
      if(inherits(combinator, "Learner")) {
        trainBests = data.frame(.llama_target=factor(breakBestTies(data, i), levels=data$performance))
        task = TaskClassif$new(id="cluster", target = ".llama_target", backend=cbind(trainBests, trf$features, combinerColumns(trainpredictions)))
        combinedmodel = combinator$clone(deep = TRUE)$train(task=task)
        featureData = matrix(nrow=nrow(tsf$features), ncol=length(clusterer))
        for(k in 1:nrow(featureData)) {
          for(j in 1:ncol(featureData)) {
            featureData[k,j] = bestcode(ensemblepredictions[[j]][[k]])
          }
        }
        if(!is.na(save.models)) {
          saveRDS(list(model=combinedmodel, train.data=task, test.data=cbind(tsf$features, combinerColumns(featureData))), file = paste(save.models, combinator$id, "combined", i, "rds", sep="."))
        }
        preds = combinedmodel$predict_newdata(newdata=cbind(tsf$features, combinerColumns(featureData)))$response
        combinedpredictions = rbind.fill(lapply(1:length(preds), function(j) {
          if(all(is.na(preds[j,drop=F]))) {
            data.frame(ids[j,,drop=F], algorithm=factor(NA), score=worstScore, iteration=i, row.names = NULL)
          } else {
            tab = as.table(sort(table(preds[j,drop=F]), decreasing=T))
            data.frame(ids[j,,drop=F], algorithm=factor(names(tab)), score=as.vector(tab), iteration=i, row.names = NULL)
          }
        }))
      } else {
        combinedpredictions = rbind.fill(lapply(1:nrow(ids), function(j) {
          df = rbind.fill(lapply(ensemblepredictions, function(x) { x[[j]] }))
          if(all(is.na(df$algorithm))) {
            data.frame(ids[j,,drop=F], algorithm=factor(NA), score=worstScore, iteration=i, row.names = NULL)
          } else {
            df = aggregate(data=df, as.formula(paste(predNames[2], predNames[1], sep="~")), sum)
            df = df[order(df$score, decreasing=bestIsHighest),]
            df$iteration = i
            cbind(ids[j,,drop=F], df, row.names = NULL)
          }
        }))
      }
      return(combinedpredictions)
    }, 1:length(data$train), level = "llama.fold"))
    
    fs = pre(data$data[data$features])
    models = lapply(1:length(clusterer), function(i) {
      task = TaskClust$new(id="clustering", backend=fs$features)
      model = clusterer[[i]]$clone(deep = TRUE)$train(task=task)
      clusters = model$predict_newdata(newdata=fs$features)$partition
      best = by(data$data, clusters, bestfun)
      return(function(newdata) {
        preds = model$predict_newdata(newdata=newdata)$partition
        lapply(1:length(preds), function(k) {
          x = preds[k]
          if(is.na(x)) {
            data.frame(algorithm = factor(NA), score = worstScore)
          } else {
            best[[which(names(best)==x)]]
          }
        })
      })
    })
    if(inherits(combinator, "Learner")) {
      trainpredictions = matrix(nrow=nrow(fs$features), ncol=length(clusterer))
      for(j in 1:length(clusterer)) {
        trainpredictions[,j] = sapply(models[[j]](fs$features), bestcode)
      }
      totalBests = data.frame(.llama_target=factor(breakBestTies(data), levels=data$performance))
      combinedmodel = combinator$clone(deep = TRUE)$train(task=TaskClassif$new(id="cluster", target = ".llama_target", backend=cbind(totalBests, fs$features, combinerColumns(trainpredictions))))
    }
    
    predictor = function(x) {
      tsf = pre(x[data$features], fs$meta)
      if(length(intersect(colnames(x), data$ids)) > 0) {
        ids = x[data$ids]
      } else {
        ids = data.frame(id = 1:nrow(x)) # don't have IDs, generate them
      }
      ensemblepredictions = list()
      for(j in 1:length(clusterer)) {
        ensemblepredictions[[j]] = models[[j]](tsf$features)
      }
      if(inherits(combinator, "Learner")) {
        featureData = matrix(nrow=nrow(tsf$features), ncol=length(clusterer))
        for(k in 1:nrow(featureData)) {
          for(j in 1:ncol(featureData)) {
            featureData[k,j] = bestcode(ensemblepredictions[[j]][[k]])
          }
        }
        preds = combinedmodel$predict_newdata(newdata=cbind(tsf$features, combinerColumns(featureData)))$response
        combinedpredictions = rbind.fill(lapply(1:length(preds), function(j) {
          if(all(is.na(preds[j,drop=F]))) {
            data.frame(ids[j,,drop=F], algorithm=factor(NA), score=worstScore, iteration=1, row.names = NULL)
          } else {
            tab = as.table(sort(table(preds[j,drop=F]), decreasing=T))
            data.frame(ids[j,,drop=F], algorithm=factor(names(tab)), score=as.vector(tab), iteration=1, row.names = NULL)
          }
        }))
      } else {
        combinedpredictions = rbind.fill(lapply(1:nrow(ids), function(j) {
          df = rbind.fill(lapply(ensemblepredictions, function(x) { x[[j]] }))
          if(all(is.na(df$algorithm))) {
            data.frame(ids[j,,drop=F], algorithm=factor(NA), score=worstScore, iteration=1, row.names = NULL)
          } else {
            df = aggregate(data=df, as.formula(paste(predNames[2], predNames[1], sep="~")), sum)
            df = df[order(df$score, decreasing=bestIsHighest),]
            df$iteration = 1
            cbind(ids[j,,drop=F], df, row.names = NULL)
          }
        }))
      }
      return(combinedpredictions)
    }
    class(predictor) = "llama.model"
    attr(predictor, "type") = "cluster"
    attr(predictor, "hasPredictions") = FALSE
    attr(predictor, "addCosts") = TRUE
    
    retval = list(predictions=predictions, models=models, predictor=predictor)
    class(retval) = "llama.model"
    attr(retval, "type") = "cluster"
    attr(retval, "hasPredictions") = TRUE
    attr(retval, "addCosts") = TRUE
    
    return(retval)
}
class(cluster) = "llama.modelFunction"
