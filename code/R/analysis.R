contributions <-
function(data=NULL) {
    if(!testClass(data, "llama.data")) {
        stop("Need data to determine contributions!")
    }
  
    #computes the coalition values, then it reduces the values of non-empty coalitions by the maximum value of a single-player coalition.
    #After computing the coalition values, it computes the actual Shapley values
    # Java is started here rather than when llama is loaded, and RWeka (if
    # installed) is loaded first: Weka add-ons such as XMeans only work if
    # RWeka is the one that starts Java
    requireNamespace("RWeka", quietly = TRUE)
    .jpackage("llama", lib.loc = dirname(system.file(package = "llama")))
    times = .jarray(as.matrix(subset(data$data, T, data$performance)), dispatch=T)
    coalitionValues = J("shapleyComputation/CoalitionValueCalculator")$computeCoalitionValues(times, data$minimize)
    J("shapleyComputation/CoalitionValueCalculator")$deductFromNonEmptyCoalitionsTheMaxSingletonValue(coalitionValues)
    
    contributions = J("shapleyComputation/ShapleyComputation")$computeShapleyValues(coalitionValues, data$minimize)
    names(contributions) = data$performance

    return(contributions)
}
