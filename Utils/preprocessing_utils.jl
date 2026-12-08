# Helper functions used by main.jl
# The file is divided in 4 modules:
#   Module 1: data preparation (one-hot encoding and normalization)
#   Module 2: neural networks (build, train and evaluate an ANN)
#   Module 3: metrics (confusion matrix and printing of the results)
#   Module 4: cross-validation (folds, ANN cross-validation and modelCrossValidation)


using Flux
using Statistics
using Random

# MODULE 1: DATA PREPARATION

# One-hot encoding of the labels
# With 2 classes it only returns one column
function oneHotEncoding(feature::AbstractVector, classes::AbstractVector)
    @assert length(classes) >= 2 "At least two classes are required"
    @assert all(in(classes), feature) "Feature contains labels outside classes"
    if length(classes) == 2
        return reshape(feature .== classes[1], :, 1)
    else
        encoded = falses(length(feature), length(classes))
        for i in eachindex(classes)
            encoded[:, i] = feature .== classes[i]
        end
        return encoded
    end
end

# If the labels are already true/false we just put them in a column
function oneHotEncoding(feature::AbstractVector{Bool})
    return reshape(feature, :, 1)
end

# If we don't give the classes, they are taken from the data
function oneHotEncoding(feature::AbstractVector)
    return oneHotEncoding(feature, unique(feature))
end

# Min-max normalization
# Min and max of each column (we always compute them with the train data)
function calculateMinMaxNormalizationParameters(dataset::AbstractArray{<:Real,2})
    min_vals = minimum(dataset, dims=1)
    max_vals = maximum(dataset, dims=1)
    println("Minimum values = ", min_vals)
    println("Maximum values = ", max_vals)
    return min_vals, max_vals
end

# (x - min) / (max - min), changes the matrix directly
function normalizeMinMax!(dataset::AbstractArray{<:Real,2},
                          normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
    @assert eltype(dataset) <: AbstractFloat "In-place normalization requires a floating-point matrix (e.g., Float32)."
    min_vals, max_vals = normalizationParameters
    ranges = max_vals .- min_vals
    ranges = ifelse.(ranges .== 0, one(eltype(ranges)), ranges)
    dataset .= (dataset .- min_vals) ./ ranges
    return dataset
end

# Same as before but returns a new matrix
function normalizeMinMax(dataset::AbstractArray{<:Real,2},
                         normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
    newDataset = copy(dataset)
    normalizeMinMax!(newDataset, normalizationParameters)
    return newDataset
end

# Zero-mean normalization, each attribute ends with mean 0 and std 1
function calculateZeroMeanNormalizationParameters(dataset::AbstractArray{<:Real,2})
    means = mean(dataset, dims=1)
    stds  = std(dataset, dims=1)
    println("Means = ", means)
    println("Standard deviations = ", stds)
    return means, stds
end

# (x - mean) / std, changes the matrix directly
function normalizeZeroMean!(dataset::AbstractArray{<:Real,2},
                            normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
    @assert eltype(dataset) <: AbstractFloat "In-place normalization requires a floating-point matrix (e.g., Float32)."
    means, stds = normalizationParameters
    # an attribute with std = 0 is constant: it is divided by 1 (it becomes 0)
    stds = ifelse.(stds .== 0, one(eltype(stds)), stds)
    dataset .= (dataset .- means) ./ stds
    return dataset
end

# Same as before but returns a new matrix
function normalizeZeroMean(dataset::AbstractArray{<:Real,2},
                           normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
    newDataset = copy(dataset)
    normalizeZeroMean!(newDataset, normalizationParameters)
    return newDataset
end

# MODULE 2: NEURAL NETWORKS

# Converts the outputs of the ANN into true/false (the most probable class is true)
function classifyOutputs(outputs::AbstractArray{<:Real,2}; threshold::Real=0.5)
    numOutputs = size(outputs, 2)
    @assert numOutputs != 2 "two output columns are not valid"
    if numOutputs == 1
        return outputs .>= threshold
    else
        (_, indicesMax) = findmax(outputs, dims=2)
        outputsBoolean = falses(size(outputs))
        outputsBoolean[indicesMax] .= true
        return outputsBoolean
    end
end

# Accuracy = percentage of patterns classified correctly
accuracy(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1}) =
    mean(outputs .== targets)

function accuracy(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2})
    @assert size(outputs) == size(targets)
    if size(targets, 2) == 1
        return accuracy(outputs[:, 1], targets[:, 1])
    else
        return mean(all(targets .== outputs, dims=2))
    end
end

accuracy(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; threshold::Real=0.5) =
    accuracy(classifyOutputs(outputs; threshold=threshold), targets)

# Builds the ANN: hidden layers with sigmoid and softmax at the output
function buildClassANN(numInputs::Int, topology::AbstractArray{<:Int,1}, numOutputs::Int;
                       transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)))
    layers = Any[]
    numInputsLayer = numInputs
    for (i, numOutputsLayer) in enumerate(topology)
        push!(layers, Dense(numInputsLayer, numOutputsLayer, transferFunctions[i]))
        numInputsLayer = numOutputsLayer
    end
    if numOutputs == 1
        push!(layers, Dense(numInputsLayer, 1, σ))
    else
        push!(layers, Dense(numInputsLayer, numOutputs, identity))
        push!(layers, softmax)
    end
    return Chain(layers...)
end

# Splits N patterns in a random way, P is the ratio that goes to the second set
function holdOut(N::Int, P::Real)

    @assert N > 0
    @assert 0 <= P <= 1

    # Generate a random permutation of the indices from 1 to N
    indices = randperm(N)

    # Calculate how many patterns will be assigned to the test set
    numTest = round(Int, N * P)

    # Take the first numTest indices for the test set
    testIndices = indices[1:numTest]

    # Use the remaining indices for the training set
    trainingIndices = indices[numTest + 1:end]

    # Return both vectors as a tuple
    return trainingIndices, testIndices
end

# Trains the ANN with Adam
# If we give a validation set it uses early stopping and returns the best network
function trainClassANN(topology::AbstractArray{<:Int,1},
            trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
            validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=
                    (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)),
            testDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=
                    (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)),
            transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
            maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
            maxEpochsVal::Int=20, showText::Bool=false)

    (trainingInputs,   trainingTargets)   = trainingDataset
    (validationInputs, validationTargets) = validationDataset
    (testInputs,       testTargets)       = testDataset

    useValidation = !isempty(validationInputs)    # early stopping only if a validation set was given
    useTest       = !isempty(testInputs)

    # Flux expects one pattern per COLUMN: transpose everything (and use Float32, Flux's native type)
    trainX = Float32.(trainingInputs');    trainY = collect(trainingTargets')
    valX   = Float32.(validationInputs');  valY   = collect(validationTargets')
    testX  = Float32.(testInputs');        testY  = collect(testTargets')

    ann = buildClassANN(size(trainingInputs, 2), topology, size(trainingTargets, 2);
                        transferFunctions=transferFunctions)

    # binary cross-entropy for one output neuron, cross-entropy for several (softmax) outputs
    lossFunction(model, x, y) = size(y, 1) == 1 ? Flux.Losses.binarycrossentropy(model(x), y) : Flux.Losses.crossentropy(model(x), y)

    opt_state = Flux.setup(Adam(learningRate), ann)

    # Histories of the loss in each cycle (cycle 0 = network with random weights, before training)
    trainingLosses   = Float32[]
    validationLosses = Float32[]
    testLosses       = Float32[]

    # Computes (and stores) the three losses with the current network
    function evaluateLosses()
        trainLoss = lossFunction(ann, trainX, trainY)
        push!(trainingLosses, trainLoss)
        valLoss = NaN32
        if useValidation
            valLoss = lossFunction(ann, valX, valY)
            push!(validationLosses, valLoss)
        end
        if useTest
            push!(testLosses, lossFunction(ann, testX, testY))
        end
        return (trainLoss, valLoss)
    end

    # cycle 0
    (trainLoss, valLoss) = evaluateLosses()
    bestValLoss = valLoss         # best validation loss found so far
    bestAnn = deepcopy(ann)       # copy of the best network found so far (for early stopping)
    epochsWithoutImprovement = 0  # consecutive cycles without improving bestValLoss
    epoch = 0
    showText && println("Epoch 0: training loss ", trainLoss, ", validation loss ", valLoss)

    # training loop: three stop criteria
    while epoch < maxEpochs && trainLoss > minLoss && epochsWithoutImprovement < maxEpochsVal
        epoch += 1
        Flux.train!(lossFunction, ann, [(trainX, trainY)], opt_state)   # one cycle (the validation set is no used here)
        (trainLoss, valLoss) = evaluateLosses()

        if useValidation
            if valLoss < bestValLoss # early stopping
                bestValLoss = valLoss
                bestAnn = deepcopy(ann)
                epochsWithoutImprovement = 0
            else
                epochsWithoutImprovement += 1
            end
        end
        showText && println("Epoch ", epoch, ": training loss ", trainLoss, ", validation loss ", valLoss)
    end

    # With validation we return the best network
    # Without validation we return the one from the last cycle
    return (useValidation ? bestAnn : ann, trainingLosses, validationLosses, testLosses)
end

# MODULE 3: METRICS

# Confusion matrix and metrics for 2 classes (true/false)
function confusionMatrix(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1})
    @assert length(outputs) == length(targets) "outputs and targets must have the same length"

    # The four cells of the confusion matrix (no loops: element-wise boolean operations + sum)
    TP = sum(outputs .& targets)              # predicted positive, really positive
    TN = sum((.!outputs) .& (.!targets))      # predicted negative, really negative
    FP = sum(outputs .& (.!targets))          # predicted positive, really negative
    FN = sum((.!outputs) .& targets)          # predicted negative, really positive
    N  = length(targets)

    acc       = (TN + TP) / N
    errorRate = (FP + FN) / N

    if TN == N || TP == N
        # Every pattern is a true negative (or every pattern a true positive):
        # the classifier is perfect, and some of the formulas would be 0/0.
        sensitivity = 1.0
        specificity = 1.0
        ppv         = 1.0
        npv         = 1.0
    else
        # Otherwise the metrics are computed with their formulas. If a denominator is 0 the
        # metric cannot be calculated and it takes the value 0 (by definition).
        sensitivity = (TP + FN) == 0 ? 0.0 : TP / (TP + FN)
        specificity = (TN + FP) == 0 ? 0.0 : TN / (TN + FP)
        ppv         = (TP + FP) == 0 ? 0.0 : TP / (TP + FP)
        npv         = (TN + FN) == 0 ? 0.0 : TN / (TN + FN)
    end

    # F1 = harmonic mean of precision (ppv) and recall (sensitivity); 0 if both are 0
    f1 = (sensitivity == 0 && ppv == 0) ? 0.0 : 2 * ppv * sensitivity / (ppv + sensitivity)

    # Rows = real class (negative, positive); columns = predicted class (negative, positive)
    confMatrix = [TN FP; FN TP]

    return (acc, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix)
end

# Same but the outputs are numbers, so first we use a threshold
function confusionMatrix(outputs::AbstractArray{<:Real,1}, targets::AbstractArray{Bool,1}; threshold::Real=0.5)
    # Real-valued outputs are turned into booleans
    # with the threshold and the previous method does all the work.
    return confusionMatrix(outputs .>= threshold, targets)
end

# Prints a confusion matrix as a table: rows = real class, columns = predicted class
function printConfusionTable(confMatrix::AbstractArray{<:Real,2}, labels::AbstractArray{<:Any,1})
    numClasses = size(confMatrix, 1)
    @assert size(confMatrix, 2) == numClasses == length(labels) "the matrix must be square, with one label per class"

    labelStrings = string.(labels)
    cellStrings  = string.(confMatrix)
    labelWidth = maximum(length.(labelStrings))
    colWidth   = max(maximum(length.(labelStrings)), maximum(length.(cellStrings))) + 3
    margin     = "  Real  "
    tableWidth = numClasses * colWidth

    println(" "^(length(margin) + labelWidth + max(0, div(tableWidth - length("Predicted"), 2))), "Predicted")
    println(" "^(length(margin) + labelWidth), join(lpad.(labelStrings, colWidth)))
    for i in 1:numClasses
        println(i == 1 ? margin : " "^length(margin), rpad(labelStrings[i], labelWidth), join(lpad.(cellStrings[i, :], colWidth)))
    end
end

# Prints the confusion matrix (as a table) and the metrics returned by confusionMatrix
function printMetrics(metrics, labels::AbstractArray{<:Any,1}=["Negative", "Positive"])
    (acc, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix) = metrics
    printConfusionTable(confMatrix, labels)
    println()
    println("Accuracy:                  ", round(acc,         digits=4))
    println("Error rate:                ", round(errorRate,   digits=4))
    println("Sensitivity (recall):      ", round(sensitivity, digits=4))
    println("Specificity:               ", round(specificity, digits=4))
    println("Positive predictive value: ", round(ppv,         digits=4))
    println("Negative predictive value: ", round(npv,         digits=4))
    println("F1-score:                  ", round(f1,          digits=4))
end

# Prints the confusion matrix and the metrics for 2 classes
function printConfusionMatrix(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1})
    printMetrics(confusionMatrix(outputs, targets))
end

function printConfusionMatrix(outputs::AbstractArray{<:Real,1}, targets::AbstractArray{Bool,1}; threshold::Real=0.5)
    printMetrics(confusionMatrix(outputs, targets; threshold=threshold))
end

# Confusion matrix for more than 2 classes: each class against the rest,
# then the weighted (or normal) average of the metrics
function confusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    @assert size(outputs, 2) == size(targets, 2) "outputs and targets must have the same number of columns"
    @assert size(outputs, 1) == size(targets, 1) "outputs and targets must have the same number of patterns"
    numClasses = size(targets, 2)
    @assert numClasses != 2 "two-column matrices are not valid: two classes are represented with ONE column"

    # One column = two-class problem -> we use the version for vectors
    if numClasses == 1
        return confusionMatrix(outputs[:, 1], targets[:, 1])
    end

    # Per-class metrics (0 by default, for classes without patterns)
    sensitivity = zeros(numClasses)
    specificity = zeros(numClasses)
    ppv         = zeros(numClasses)
    npv         = zeros(numClasses)
    f1          = zeros(numClasses)

    for numClass in 1:numClasses
        if any(targets[:, numClass])
            # class numClass = "positive", all the other classes together = "negative"
            metrics = confusionMatrix(outputs[:, numClass], targets[:, numClass])
            sensitivity[numClass] = metrics[3]
            specificity[numClass] = metrics[4]
            ppv[numClass]         = metrics[5]
            npv[numClass]         = metrics[6]
            f1[numClass]          = metrics[7]
        end
    end

    # Confusion matrix: rows = real class, columns = predicted class
    confMatrix = [sum(targets[:, i] .& outputs[:, j]) for i in 1:numClasses, j in 1:numClasses]

    if weighted
        # Weighted average: each class counts in proportion to its number of real patterns.
        patternsPerClass = vec(sum(targets, dims=1))
        classWeights     = patternsPerClass ./ sum(patternsPerClass)
        sensitivityValue = sum(classWeights .* sensitivity)
        specificityValue = sum(classWeights .* specificity)
        ppvValue         = sum(classWeights .* ppv)
        npvValue         = sum(classWeights .* npv)
        f1Value          = sum(classWeights .* f1)
    else
        # Macro average: all the classes count the same, whatever their size
        sensitivityValue = mean(sensitivity)
        specificityValue = mean(specificity)
        ppvValue         = mean(ppv)
        npvValue         = mean(npv)
        f1Value          = mean(f1)
    end

    # The accuracy is not computed per class: a pattern is right only if its whole row matches
    acc       = accuracy(outputs, targets)
    errorRate = 1 - acc

    return (acc, errorRate, sensitivityValue, specificityValue, ppvValue, npvValue, f1Value, confMatrix)
end

# Same but with the real outputs of the model
function confusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; threshold::Real=0.5, weighted::Bool=true)
    return confusionMatrix(classifyOutputs(outputs; threshold=threshold), targets; weighted=weighted)
end

# Version with the labels as text, we also pass the list of classes
function confusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1}; weighted::Bool=true)
    @assert length(outputs) == length(targets) "outputs and targets must have the same length"
    # All labels must be known classes
    @assert all([in(label, classes) for label in outputs]) "some predicted labels are not in `classes`"
    @assert all([in(label, classes) for label in targets]) "some real labels are not in `classes`"
    return confusionMatrix(oneHotEncoding(outputs, classes), oneHotEncoding(targets, classes); weighted=weighted)
end

# Same as before but the classes are taken from the data
function confusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}; weighted::Bool=true)
    realClasses = unique(targets)
    @assert all([in(label, realClasses) for label in outputs]) "there are predicted labels that do not appear in the targets"
    classes = unique(vcat(targets, outputs))
    return confusionMatrix(outputs, targets, classes; weighted=weighted)
end

# Print functions for more than 2 classes
function printConfusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    numClasses = size(targets, 2)
    labels = numClasses == 1 ? ["Negative", "Positive"] : ["Class $i" for i in 1:numClasses]
    printMetrics(confusionMatrix(outputs, targets; weighted=weighted), labels)
end

function printConfusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; threshold::Real=0.5, weighted::Bool=true)
    numClasses = size(targets, 2)
    labels = numClasses == 1 ? ["Negative", "Positive"] : ["Class $i" for i in 1:numClasses]
    printMetrics(confusionMatrix(outputs, targets; threshold=threshold, weighted=weighted), labels)
end

function printConfusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1}; weighted::Bool=true)
    # With two classes the positive class is the FIRST of `classes`
    labels = length(classes) == 2 ? string.([classes[2], classes[1]]) : string.(classes)
    printMetrics(confusionMatrix(outputs, targets, classes; weighted=weighted), labels)
end

function printConfusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}; weighted::Bool=true)
    classes = unique(vcat(targets, outputs))
    printConfusionMatrix(outputs, targets, classes; weighted=weighted)
end

# MODULE 4: CROSS-VALIDATION

# Gives a fold number (from 1 to k) to each of the N patterns
function crossvalidation(N::Int64, k::Int64)
    @assert N >= 0 "N cannot be negative"
    @assert k > 0 "k must be positive"
    folds = repeat(1:k, outer = ceil(Int, N / k))   
    folds = folds[1:N]                             
    shuffle!(folds)                                
    return folds                                 
end

# Stratified version for 2 classes
function crossvalidation(targets::AbstractArray{Bool,1}, k::Int64)
    indices = zeros(Int64, length(targets))                    
    indices[targets]   = crossvalidation(sum(targets), k)      
    indices[.!targets] .= crossvalidation(sum(.!targets), k)    
    return indices                                              
end

# Stratified version for more than 2 classes (one column per class)
function crossvalidation(targets::AbstractArray{Bool,2}, k::Int64)
    # With a single column (two classes) the negatives are not a column of their own:
    # the vector version takes care of both classes.
    if size(targets, 2) == 1
        return crossvalidation(targets[:, 1], k)
    end
    indices = zeros(Int64, size(targets, 1))                                            
    for numClass in axes(targets, 2)                                                     
        indices[targets[:, numClass]] = crossvalidation(sum(targets[:, numClass]), k)   
    end
    return indices                                                                       
end

# Version for labels as text
function crossvalidation(targets::AbstractArray{<:Any,1}, k::Int64)
    return crossvalidation(oneHotEncoding(targets), k)
end

# Cross-validation of an ANN: in each fold it trains the network numExecutions times
# and returns the mean and std of each metric
function ANNCrossValidation(topology::AbstractArray{<:Int,1},
        dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{<:Any,1}},
        crossValidationIndices::Array{Int64,1};
        numExecutions::Int=50,
        transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
        maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
        validationRatio::Real=0, maxEpochsVal::Int=20)

    (inputs, targets) = dataset
    @assert size(inputs, 1) == length(targets) "inputs and targets must have the same number of patterns"
    @assert length(targets) == length(crossValidationIndices) "one fold index per pattern is needed"
    @assert all(crossValidationIndices .>= 1) "fold indices start at 1"
    @assert numExecutions > 0 "numExecutions must be at least 1"
    @assert 0 <= validationRatio < 1 "validationRatio must be between 0 and 1"

    classes    = unique(targets)
    numClasses = length(classes)
    targetsOneHot = oneHotEncoding(targets, classes)

    numFolds = maximum(crossValidationIndices)

    testAccuracy    = Array{Float64,1}(undef, numFolds)
    testErrorRate   = Array{Float64,1}(undef, numFolds)
    testSensitivity = Array{Float64,1}(undef, numFolds)
    testSpecificity = Array{Float64,1}(undef, numFolds)
    testPPV          = Array{Float64,1}(undef, numFolds)
    testNPV          = Array{Float64,1}(undef, numFolds)
    testF1           = Array{Float64,1}(undef, numFolds)

    globalConfMatrix = zeros(Float64, numClasses, numClasses)

    for numFold in 1:numFolds
        # training and test subsets of this fold
        trainingInputs  = inputs[crossValidationIndices .!= numFold, :]
        testInputs      = inputs[crossValidationIndices .== numFold, :]
        trainingTargets = targetsOneHot[crossValidationIndices .!= numFold, :]
        testTargets     = targetsOneHot[crossValidationIndices .== numFold, :]

        # results of each execution of this fold
        accuraciesExec    = Array{Float64,1}(undef, numExecutions)
        errorRatesExec    = Array{Float64,1}(undef, numExecutions)
        sensitivitiesExec = Array{Float64,1}(undef, numExecutions)
        specificitiesExec = Array{Float64,1}(undef, numExecutions)
        ppvsExec          = Array{Float64,1}(undef, numExecutions)
        npvsExec          = Array{Float64,1}(undef, numExecutions)
        f1sExec           = Array{Float64,1}(undef, numExecutions)
        confMatricesExec  = Array{Float64,3}(undef, numClasses, numClasses, numExecutions)

        for numExecution in 1:numExecutions
            if validationRatio > 0
                adjustedRatio = validationRatio * size(inputs, 1) / size(trainingInputs, 1)
                @assert adjustedRatio < 1 "validationRatio is too large for the size of the training subset"
                (trainIndices, validationIndices) = holdOut(size(trainingInputs, 1), adjustedRatio)
                (ann, trainLosses, validationLosses, testLosses) = trainClassANN(topology,
                    (trainingInputs[trainIndices, :], trainingTargets[trainIndices, :]);
                    validationDataset=(trainingInputs[validationIndices, :], trainingTargets[validationIndices, :]),
                    transferFunctions=transferFunctions, maxEpochs=maxEpochs, minLoss=minLoss,
                    learningRate=learningRate, maxEpochsVal=maxEpochsVal)
            else
                (ann, trainLosses, validationLosses, testLosses) = trainClassANN(topology,
                    (trainingInputs, trainingTargets);
                    transferFunctions=transferFunctions, maxEpochs=maxEpochs, minLoss=minLoss,
                    learningRate=learningRate, maxEpochsVal=maxEpochsVal)
            end

            # test: ANN outputs (patterns in columns) -> transpose to have patterns in rows
            testOutputs = ann(Float32.(testInputs'))'
            metrics = confusionMatrix(testOutputs, testTargets)

            accuraciesExec[numExecution]    = metrics[1]
            errorRatesExec[numExecution]    = metrics[2]
            sensitivitiesExec[numExecution] = metrics[3]
            specificitiesExec[numExecution] = metrics[4]
            ppvsExec[numExecution]          = metrics[5]
            npvsExec[numExecution]          = metrics[6]
            f1sExec[numExecution]           = metrics[7]
            confMatricesExec[:, :, numExecution] = metrics[8]
        end

        # average of the executions of this fold
        testAccuracy[numFold]    = mean(accuraciesExec)
        testErrorRate[numFold]   = mean(errorRatesExec)
        testSensitivity[numFold] = mean(sensitivitiesExec)
        testSpecificity[numFold] = mean(specificitiesExec)
        testPPV[numFold]         = mean(ppvsExec)
        testNPV[numFold]         = mean(npvsExec)
        testF1[numFold]          = mean(f1sExec)

        # mean() with dims=3 returns a 3D array with one slice: take the 2D matrix and add it to the global one
        globalConfMatrix .+= mean(confMatricesExec, dims=3)[:, :, 1]
    end

    return ((mean(testAccuracy),    std(testAccuracy)),
            (mean(testErrorRate),   std(testErrorRate)),
            (mean(testSensitivity), std(testSensitivity)),
            (mean(testSpecificity), std(testSpecificity)),
            (mean(testPPV),         std(testPPV)),
            (mean(testNPV),         std(testNPV)),
            (mean(testF1),          std(testF1)),
            globalConfMatrix)
end

# Reads a hyperparameter from the dictionary, or returns the default value
function getHyperparameter(hyperparameters::Dict, name::String, default=nothing)
    if haskey(hyperparameters, name)
        return hyperparameters[name]
    elseif haskey(hyperparameters, Symbol(name))
        return hyperparameters[Symbol(name)]
    else
        return default
    end
end

# Cross-validation for ANN, SVM, decision tree and kNN
# This is the function that main.jl uses to choose the hyperparameters
function modelCrossValidation(
        modelType::Symbol, modelHyperparameters::Dict,
        dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{<:Any,1}},
        crossValidationIndices::Array{Int64,1})
    if modelType == :ANN
        topology = getHyperparameter(modelHyperparameters, "topology")
        @assert !isnothing(topology) "the topology is required to train an ANN"
        return ANNCrossValidation(topology, dataset, crossValidationIndices;
            numExecutions     = Int(getHyperparameter(modelHyperparameters, "numExecutions", 50)),
            transferFunctions = getHyperparameter(modelHyperparameters, "transferFunctions", fill(σ, length(topology))),
            maxEpochs         = Int(getHyperparameter(modelHyperparameters, "maxEpochs", 1000)),
            minLoss           = getHyperparameter(modelHyperparameters, "minLoss", 0.0),
            learningRate      = getHyperparameter(modelHyperparameters, "learningRate", 0.01),
            validationRatio   = getHyperparameter(modelHyperparameters, "validationRatio", 0),
            maxEpochsVal      = Int(getHyperparameter(modelHyperparameters, "maxEpochsVal", 20)))
    end
    @assert modelType in (:SVC, :DecisionTreeClassifier, :KNeighborsClassifier) "model type not supported: $modelType"

    (inputs, targets) = dataset
    @assert size(inputs, 1) == length(targets) "inputs and targets must have the same number of patterns"
    @assert length(targets) == length(crossValidationIndices) "one fold index per pattern is needed"

    # labels as Strings (avoids type problems in some MLJ models) and the classes, computed ONCE
    targets = string.(targets)
    classes = unique(targets)

    numFolds = maximum(crossValidationIndices)

    # seven vectors (one value per fold) and the global confusion matrix
    testAccuracy    = Array{Float64,1}(undef, numFolds)
    testErrorRate   = Array{Float64,1}(undef, numFolds)
    testSensitivity = Array{Float64,1}(undef, numFolds)
    testSpecificity = Array{Float64,1}(undef, numFolds)
    testPPV         = Array{Float64,1}(undef, numFolds)
    testNPV         = Array{Float64,1}(undef, numFolds)
    testF1          = Array{Float64,1}(undef, numFolds)
    globalConfMatrix = zeros(Float64, length(classes), length(classes))

    for numFold in 1:numFolds
        trainingInputs  = inputs[crossValidationIndices .!= numFold, :]
        testInputs      = inputs[crossValidationIndices .== numFold, :]
        trainingTargets = targets[crossValidationIndices .!= numFold]
        testTargets     = targets[crossValidationIndices .== numFold]

        # new model for each fold, with the given hyperparameters
        if modelType == :SVC
            kernel = getHyperparameter(modelHyperparameters, "kernel")
            C      = Float64(getHyperparameter(modelHyperparameters, "C", 1.0))
            if kernel == "linear"
                model = SVMClassifier(kernel=LIBSVM.Kernel.Linear, cost=C)
            elseif kernel == "rbf"
                model = SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=C,
                    gamma=Float64(getHyperparameter(modelHyperparameters, "gamma")))
            elseif kernel == "sigmoid"
                model = SVMClassifier(kernel=LIBSVM.Kernel.Sigmoid, cost=C,
                    gamma=Float64(getHyperparameter(modelHyperparameters, "gamma")),
                    coef0=Float64(getHyperparameter(modelHyperparameters, "coef0")))
            elseif kernel == "poly"
                model = SVMClassifier(kernel=LIBSVM.Kernel.Polynomial, cost=C,
                    gamma=Float64(getHyperparameter(modelHyperparameters, "gamma")),
                    degree=Int32(getHyperparameter(modelHyperparameters, "degree")),
                    coef0=Float64(getHyperparameter(modelHyperparameters, "coef0")))
            else
                error("unknown kernel: $kernel (use \"linear\", \"rbf\", \"sigmoid\" or \"poly\")")
            end
        elseif modelType == :DecisionTreeClassifier
            model = DTClassifier(max_depth=Int(getHyperparameter(modelHyperparameters, "max_depth")),
                                 rng=Random.MersenneTwister(1))
        else  # :KNeighborsClassifier
            model = kNNClassifier(K=Int(getHyperparameter(modelHyperparameters, "n_neighbors")))
        end

        # machine (model + training data) and training
        mach = MLJ.machine(model, MLJ.table(trainingInputs), MLJ.categorical(trainingTargets))
        MLJ.fit!(mach, verbosity=0)

        # predictions: SVM returns labels, trees and kNN return probabilities -> most probable class
        rawOutputs = MLJ.predict(mach, MLJ.table(testInputs))
        testOutputs = (modelType == :SVC) ? string.(rawOutputs) : string.(MLJ.mode.(rawOutputs))

        # metrics with the version of confusionMatrix that receives the classes
        metrics = confusionMatrix(testOutputs, testTargets, classes)

        testAccuracy[numFold]    = metrics[1]
        testErrorRate[numFold]   = metrics[2]
        testSensitivity[numFold] = metrics[3]
        testSpecificity[numFold] = metrics[4]
        testPPV[numFold]         = metrics[5]
        testNPV[numFold]         = metrics[6]
        testF1[numFold]          = metrics[7]
        globalConfMatrix .+= metrics[8]
    end

    return ((mean(testAccuracy),    std(testAccuracy)),
            (mean(testErrorRate),   std(testErrorRate)),
            (mean(testSensitivity), std(testSensitivity)),
            (mean(testSpecificity), std(testSpecificity)),
            (mean(testPPV),         std(testPPV)),
            (mean(testNPV),         std(testNPV)),
            (mean(testF1),          std(testF1)),
            globalConfMatrix)
end
