# Machine Learning I - Final project: Durum wheat kernel classification
# Classes: Foreign, Starchy and Vitreous (3000 samples each, 236 features)
#
# We compare 4 approaches and in each one we test ANN, SVM, decision tree,
# kNN and an ensemble:
#   A1: min-max normalization
#   A2: zero-mean normalization
#   A3: PCA (95% of the variance)
#   A4: LDA (2 components)
# The hyperparameters are chosen with 5-fold cross-validation on the train set,
# the test set is only used at the end
#
# Modules of the project:
#   main.jl: loads the data, prepares the approaches and runs the experiments
#   Utils/preprocessing_utils.jl: our helper functions (data preparation, neural networks,
#   metrics and cross-validation)

# Packages
using Random
using Statistics
using DataFrames
using XLSX
using Plots
using Flux
import MLJ
import LIBSVM
import DecisionTree
import NearestNeighborModels

# MLJ models. They are loaded before the utils file because
# modelCrossValidation uses these names
SVMClassifier = MLJ.@load SVC pkg=LIBSVM verbosity=0
DTClassifier  = MLJ.@load DecisionTreeClassifier pkg=DecisionTree verbosity=0
kNNClassifier = MLJ.@load KNNClassifier pkg=NearestNeighborModels verbosity=0
PCAModel      = MLJ.@load PCA pkg=MultivariateStats verbosity=0
LDAModel      = MLJ.@load LDA pkg=MultivariateStats verbosity=0

# Looks for a folder next to main.jl (works with "Utils" or "utils")
function findFolder(folderName::String)
    for candidate in (folderName, lowercase(folderName))
        path = joinpath(@__DIR__, candidate)
        if isdir(path)
            return path
        end
    end
    error("Folder '$folderName' not found next to main.jl")
end

# Module with our helper functions (data preparation, neural networks, metrics, cross-validation)
include(joinpath(findFolder("Utils"), "preprocessing_utils.jl"))

# Folder where all the figures are saved
figuresFolder = joinpath(@__DIR__, "Figures")
mkpath(figuresFolder)

# Random seed for reproducibility
Random.seed!(42)

# 1. Load the dataset
datasetFolder = findFolder("Datasets")
dataFileName = "Durum Wheat Features.xlsx"
df = DataFrame(XLSX.readtable(joinpath(datasetFolder, dataFileName), "Sayfa1"; infer_eltypes=true))

# Every column except "Target" is a numeric feature
featureNames = [c for c in names(df) if c != "Target"]
inputs  = Float32.(Matrix(df[:, featureNames]))
targets = String.(df.Target)
classes = sort(unique(targets))

println("Samples: ", size(inputs, 1), " | Features: ", size(inputs, 2))
println("Missing values: ", sum(count(ismissing, col) for col in eachcol(df)))
println("Duplicated rows: ", sum(nonunique(df)))
classCounts = [count(==(c), targets) for c in classes]
for (c, n) in zip(classes, classCounts)
    println("  Class ", c, ": ", n, " samples")
end

# Figure: class distribution
bar(classes, classCounts, legend=false, title="Class distribution", ylabel="Number of samples", color=:steelblue)
savefig(joinpath(figuresFolder, "class_distribution.png"))

# 2. Split train/test (80% / 20%)
# Uses holdOut and crossvalidation from the utils module
testRatio = 0.2
trainIndices = Int[]
testIndices  = Int[]
for c in classes
    classIndices = findall(==(c), targets)
    classTrain, classTest = holdOut(length(classIndices), testRatio)
    append!(trainIndices, classIndices[classTrain])
    append!(testIndices,  classIndices[classTest])
end
sort!(trainIndices)
sort!(testIndices)

trainInputs  = inputs[trainIndices, :]
testInputs   = inputs[testIndices, :]
trainTargets = targets[trainIndices]
testTargets  = targets[testIndices]
println("Train samples: ", length(trainTargets), " | Test samples: ", length(testTargets))

# The SAME cross-validation folds are used for every model and every approach
Random.seed!(42)
foldIndices = crossvalidation(trainTargets, 5)


# 3. Preparing the 4 approaches
# Everything (min, max, mean, PCA, LDA) is fitted with the train set only
# and then applied to the test set
# Uses the normalization functions from the utils module (data preparation)

# Approach1: min-max normalization of all the features
minMaxParameters = calculateMinMaxNormalizationParameters(trainInputs)
trainA1 = normalizeMinMax(trainInputs, minMaxParameters)
testA1  = normalizeMinMax(testInputs,  minMaxParameters)

# Approach2: zero-mean normalization of all the features
zeroMeanParameters = calculateZeroMeanNormalizationParameters(trainInputs)
trainA2 = normalizeZeroMean(trainInputs, zeroMeanParameters)
testA2  = normalizeZeroMean(testInputs,  zeroMeanParameters)

# Approach3: PCA keeping 95% of the variance, fitted on the min-max training data
pcaMachine = MLJ.machine(PCAModel(variance_ratio=0.95), MLJ.table(trainA1))
MLJ.fit!(pcaMachine, verbosity=0)
trainA3 = Float32.(MLJ.matrix(MLJ.transform(pcaMachine, MLJ.table(trainA1))))
testA3  = Float32.(MLJ.matrix(MLJ.transform(pcaMachine, MLJ.table(testA1))))
println("A3 (PCA): ", size(trainA1, 2), " features -> ", size(trainA3, 2), " components")

# Approach4: LDA, fitted on the min-max training data
ldaMachine = MLJ.machine(LDAModel(), MLJ.table(Float64.(trainA1)), MLJ.categorical(trainTargets))
MLJ.fit!(ldaMachine, verbosity=0)
trainA4 = Float32.(MLJ.matrix(MLJ.transform(ldaMachine, MLJ.table(Float64.(trainA1)))))
testA4  = Float32.(MLJ.matrix(MLJ.transform(ldaMachine, MLJ.table(Float64.(testA1)))))
println("A4 (LDA): ", size(trainA1, 2), " features -> ", size(trainA4, 2), " components")

# Figure: training data on the first 2 PCA components and on the 2 LDA components
function scatterByClass(data, title, xLabel, yLabel)
    p = plot(title=title, xlabel=xLabel, ylabel=yLabel, titlefontsize=10)
    for c in classes
        rows = trainTargets .== c
        scatter!(p, data[rows, 1], data[rows, 2], label=c, markersize=2, markerstrokewidth=0, alpha=0.5)
    end
    return p
end
plot(scatterByClass(trainA3, "PCA (first 2 components)", "PC 1", "PC 2"),
     scatterByClass(trainA4, "LDA (2 components)", "LD 1", "LD 2"),
     layout=(1, 2), size=(1100, 450), left_margin=5Plots.mm, bottom_margin=5Plots.mm)
savefig(joinpath(figuresFolder, "PCA_vs_LDA_training_data.png"))

approaches = [
    ("A1_MinMax",   "A1: Min-max, all features",   trainA1, testA1),
    ("A2_ZeroMean", "A2: Zero-mean, all features", trainA2, testA2),
    ("A3_PCA",      "A3: PCA 95% variance",        trainA3, testA3),
    ("A4_LDA",      "A4: LDA 2 components",        trainA4, testA4),
]

# 4. Hyperparameters that we test in each model

# ANN: 8 architectures, 4 with one hidden layer and 4 with two hidden layers
annConfigurations = [
    Dict{String, Any}(
        "label" => string(topology),"topology" => topology, "learningRate" => 0.01,"maxEpochs" => 500,
        "maxEpochsVal" => 20, "validationRatio" => 0.15,"numExecutions" => 5)
    for topology in ([16], [32], [64], [128], [16, 8], [32, 16], [64, 32], [128, 64])
]

# SVM: 9 configurations with 3 kernels and several values of C
# Gamma depends on the number of features, that's why this is a function
function svmConfigurations(numFeatures::Int)
    g = 1 / numFeatures
    return [
        Dict{String, Any}("label" => "linear C=0.1", "kernel" => "linear", "C" => 0.1),
        Dict{String, Any}("label" => "linear C=1",   "kernel" => "linear", "C" => 1.0),
        Dict{String, Any}("label" => "linear C=10",  "kernel" => "linear", "C" => 10.0),
        Dict{String, Any}("label" => "linear C=100", "kernel" => "linear", "C" => 100.0),
        Dict{String, Any}("label" => "rbf C=1",      "kernel" => "rbf", "C" => 1.0,   "gamma" => g),
        Dict{String, Any}("label" => "rbf C=10",     "kernel" => "rbf", "C" => 10.0,  "gamma" => g),
        Dict{String, Any}("label" => "rbf C=100",    "kernel" => "rbf", "C" => 100.0, "gamma" => g),
        Dict{String, Any}("label" => "rbf C=10 g*10", "kernel" => "rbf", "C" => 10.0, "gamma" => 10 * g),
        Dict{String, Any}("label" => "poly2 C=10",   "kernel" => "poly", "C" => 10.0, "gamma" => g,
                          "degree" => 2, "coef0" => 1.0),
    ]
end

# Decision tree: 7 maximum depths
treeConfigurations = [Dict{String, Any}("label" => "depth=$d", "max_depth" => d)
                      for d in [2, 4, 6, 8, 10, 15, 20]]

# kNN: 6 values of k
knnConfigurations = [Dict{String, Any}("label" => "k=$k", "n_neighbors" => k)
                     for k in [1, 3, 5, 7, 9, 11]]

# 5. Helper functions of main.jl
# They use trainClassANN, oneHotEncoding and confusionMatrix from the utils module

# Runs modelCrossValidation for every configuration and returns
# all the results and the position of the best one (best CV accuracy)
function crossValidateGrid(modelType::Symbol, configurations, trainX)
    results = []
    for (i, params) in enumerate(configurations)
        Random.seed!(1000 + i)
        cv = modelCrossValidation(modelType, params, (trainX, trainTargets), foldIndices)
        push!(results, (label = params["label"], params = params,
                        accuracy = cv[1][1], accuracyStd = cv[1][2],
                        f1 = cv[7][1], f1Std = cv[7][2]))
        println("  ", rpad(params["label"], 16),
                " -> CV accuracy = ", round(cv[1][1], digits=4), " ± ", round(cv[1][2], digits=4),
                " | CV F1 = ", round(cv[7][1], digits=4), " ± ", round(cv[7][2], digits=4))
    end
    bestIndex = argmax([r.accuracy for r in results])
    return results, bestIndex
end

# Creates an (untrained) MLJ model with the given hyperparameters
function buildMLJModel(modelType::Symbol, params::Dict)
    if modelType == :SVC
        kernel = params["kernel"]
        C = Float64(params["C"])
        if kernel == "linear"
            return SVMClassifier(kernel=LIBSVM.Kernel.Linear, cost=C)
        elseif kernel == "rbf"
            return SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=C,gamma=Float64(params["gamma"]))
        else  # "poly"
            return SVMClassifier(kernel=LIBSVM.Kernel.Polynomial, cost=C,gamma=Float64(params["gamma"]), degree=Int32(params["degree"]), coef0=Float64(params["coef0"]))
        end
    elseif modelType == :DecisionTreeClassifier
        return DTClassifier(max_depth=params["max_depth"], rng=Random.MersenneTwister(1))
    else  # :KNeighborsClassifier
        return kNNClassifier(K=params["n_neighbors"])
    end
end

# Trains an MLJ model (SVM, tree or kNN) and returns the predicted labels of testX
function trainAndPredictMLJ(modelType::Symbol, params::Dict, trainX, trainY, testX)
    model = buildMLJModel(modelType, params)
    machine = MLJ.machine(model, MLJ.table(trainX), MLJ.categorical(trainY))
    MLJ.fit!(machine, verbosity=0)
    rawOutputs = MLJ.predict(machine, MLJ.table(testX))
    # SVM returns labels; trees and kNN return probabilities(most probable class)
    return modelType == :SVC ? string.(rawOutputs) : string.(MLJ.mode.(rawOutputs))
end

# Trains ANN using early stopping
# Returns the predicted labels of testX and the loss histories
function trainAndPredictANN(params::Dict, trainX, trainY, testX)
    annTrain, annValidation = holdOut(size(trainX, 1), params["validationRatio"])
    trainYOneHot = oneHotEncoding(trainY, classes)
    ann, trainLosses, validationLosses, _ = trainClassANN(
        params["topology"],
        (trainX[annTrain, :], trainYOneHot[annTrain, :]);
        validationDataset = (trainX[annValidation, :], trainYOneHot[annValidation, :]),
        maxEpochs = params["maxEpochs"],
        maxEpochsVal = params["maxEpochsVal"],
        learningRate = params["learningRate"])
    outputs = ann(Float32.(testX'))'
    predicted = [classes[argmax(outputs[row, :])] for row in axes(outputs, 1)]
    return predicted, trainLosses, validationLosses
end

# Same call for every model type (used by the ensemble)
function trainAndPredict(modelType::Symbol, params::Dict, trainX, trainY, testX)
    if modelType == :ANN
        predicted, _, _ = trainAndPredictANN(params, trainX, trainY, testX)
        return predicted
    else
        return trainAndPredictMLJ(modelType, params, trainX, trainY, testX)
    end
end

# Majority voting of the predictions of several models
# If the 3 models say something different we keep the first one (the best in CV)
function majorityVote(predictionsPerModel)
    numPatterns = length(predictionsPerModel[1])
    votes = String[]
    for i in 1:numPatterns
        labels = [predictions[i] for predictions in predictionsPerModel]
        counts = [count(==(c), labels) for c in classes]
        if count(==(maximum(counts)), counts) == 1
            push!(votes, classes[argmax(counts)])
        else
            push!(votes, labels[1])
        end
    end
    return votes
end

# 5-fold cross-validation of the ensemble, with the same folds as the other models
function ensembleCrossValidation(members, trainX) 
    numFolds = maximum(foldIndices)
    accuracies = zeros(numFolds)
    f1Scores   = zeros(numFolds)
    for fold in 1:numFolds
        foldTrainX = trainX[foldIndices .!= fold, :]
        foldTestX  = trainX[foldIndices .== fold, :]
        foldTrainY = trainTargets[foldIndices .!= fold]
        foldTestY  = trainTargets[foldIndices .== fold]
        predictions = [trainAndPredict(m.modelType, m.params, foldTrainX, foldTrainY, foldTestX)
                       for m in members]
        metrics = confusionMatrix(majorityVote(predictions), foldTestY, classes)
        accuracies[fold] = metrics[1]
        f1Scores[fold]   = metrics[7]
    end
    return mean(accuracies), std(accuracies), mean(f1Scores), std(f1Scores)
end

# Heatmap of a confusion matrix (rows = real class, columns = predicted class)
function plotConfusionMatrix(confMatrix, title::String)
    n = length(classes)
    p = heatmap(1:n, 1:n, confMatrix, yflip=true, color=:Blues, colorbar=false,xticks=(1:n, classes), yticks=(1:n, classes),
                xlabel="Predicted", ylabel="Real", title=title, titlefontsize=10)
    annotations = [(j, i, text(string(confMatrix[i, j]), 9)) for i in 1:n for j in 1:n]
    plot!(p, annotations=annotations)
    return p
end

# 6. Runs one approach: CV of the 4 models, final models trained with all the
# train set, test results, ensemble and figures
# Uses modelCrossValidation and printConfusionMatrix from the utils module
function runApproach(shortName::String, title::String, trainX, testX)
    println("\n", "="^75)
    println(title, "  (", size(trainX, 2), " features)")
    println("="^75)

    modelGrids = [
        ("ANN",           :ANN,                    annConfigurations),
        ("SVM",           :SVC,                    svmConfigurations(size(trainX, 2))),
        ("Decision Tree", :DecisionTreeClassifier, treeConfigurations),
        ("kNN",           :KNeighborsClassifier,   knnConfigurations),
    ]

    modelSummaries = [] # one row per model: CV and test results
    cvPlots = []        # one CV plot per technique
    cmPlots = []        # one confusion matrix per model

    for (modelName, modelType, configurations) in modelGrids
        println("\n--- ", modelName, " (", title, ") ---")
        results, bestIndex = crossValidateGrid(modelType, configurations, trainX)
        best = results[bestIndex]
        println("Best ", modelName, " according to CV: ", best.label,
                " (accuracy = ", round(best.accuracy, digits=4), ")")

        # Final model trained with the whole training set, evaluated once on test
        Random.seed!(2000)
        if modelType == :ANN
            predicted, trainLosses, validationLosses = trainAndPredictANN(best.params, trainX, trainTargets, testX)
            plot(0:length(trainLosses)-1, trainLosses, label="Training loss", xlabel="Epoch",
                 ylabel="Cross-entropy", title="Best ANN $(best.label) - $title", titlefontsize=10)
            plot!(0:length(validationLosses)-1, validationLosses, label="Validation loss")
            savefig(joinpath(figuresFolder, "$(shortName)_ANN_losses.png"))
        else
            predicted = trainAndPredictMLJ(modelType, best.params, trainX, trainTargets, testX)
        end

        testMetrics = confusionMatrix(predicted, testTargets, classes)
        println("\nTest results of the best ", modelName, ":")
        printConfusionMatrix(predicted, testTargets, classes)

        push!(modelSummaries, (model = modelName, modelType = modelType, params = best.params,label = best.label, cvAccuracy = best.accuracy,
                        cvStd = best.accuracyStd, testAccuracy = testMetrics[1],testF1 = testMetrics[7], predicted = predicted))

        # CV accuracy of every configuration (with standard deviation)
        n = length(results)
        push!(cvPlots, plot(1:n, [r.accuracy for r in results], yerror=[r.accuracyStd for r in results],
                            marker=:circle, legend=false, title=modelName,xticks=(1:n, [r.label for r in results]), xrotation=45, ylabel="CV accuracy", titlefontsize=10, tickfontsize=7))
        push!(cmPlots, plotConfusionMatrix(testMetrics[8], "$modelName ($(best.label))"))
    end

    plot(cvPlots..., layout=(2, 2), size=(1100, 850), bottom_margin=8Plots.mm,plot_title="5-fold CV accuracy - $title", plot_titlefontsize=11)
    savefig(joinpath(figuresFolder, "$(shortName)_cross_validation.png"))

    #  Ensemble: majority voting of the 3 models with the best CV accuracy 
    sortedModels = sort(modelSummaries, by = s -> s.cvAccuracy, rev = true)
    members = sortedModels[1:3]
    println("\n--- Ensemble (majority voting) of: ", join([m.model for m in members], ", "), " ---")

    Random.seed!(3000)
    ensembleCV = ensembleCrossValidation(members, trainX)
    println("Ensemble CV accuracy = ", round(ensembleCV[1], digits=4), " ± ", round(ensembleCV[2], digits=4), " | CV F1 = ", round(ensembleCV[3], digits=4), " ± ", round(ensembleCV[4], digits=4))

    # On test we reuse the predictions of the final models (trained on the whole train set)
    ensemblePredicted = majorityVote([m.predicted for m in members])
    ensembleMetrics = confusionMatrix(ensemblePredicted, testTargets, classes)
    println("\nTest results of the ensemble:")
    printConfusionMatrix(ensemblePredicted, testTargets, classes)

    push!(modelSummaries, (model = "Ensemble", modelType = :Ensemble, params = Dict{String, Any}(), label = join([m.model for m in members], "+"),
                    cvAccuracy = ensembleCV[1], cvStd = ensembleCV[2],testAccuracy = ensembleMetrics[1], testF1 = ensembleMetrics[7],
                    predicted = ensemblePredicted))
    push!(cmPlots, plotConfusionMatrix(ensembleMetrics[8], "Ensemble"))

    plot(cmPlots..., layout=(2, 3), size=(1200, 750),plot_title="Test confusion matrices - $title", plot_titlefontsize=11)
    savefig(joinpath(figuresFolder, "$(shortName)_confusion_matrices.png"))

    return modelSummaries
end

# 7. Run the 4 approaches
allSummaries = []
for (shortName, title, trainX, testX) in approaches
    push!(allSummaries, runApproach(shortName, title, trainX, testX))
end

# 8. Final comparison of all approaches
println("\n", "="^75)
println("FINAL SUMMARY")
println("="^75)
println(rpad("Approach", 18), rpad("Model", 15), rpad("Best config", 28),
        rpad("CV accuracy", 20), rpad("Test acc.", 11), "Test F1")
for (a, modelSummaries) in enumerate(allSummaries)
    for s in modelSummaries
        println(rpad(approaches[a][1], 18), rpad(s.model, 15), rpad(s.label, 28),
                rpad(string(round(s.cvAccuracy, digits=4), " ± ", round(s.cvStd, digits=4)), 20),
                rpad(string(round(s.testAccuracy, digits=4)), 11),
                round(s.testF1, digits=4))
    end
end

# Figure: test accuracy of every model in every approach
approachNames = [a[1] for a in approaches]
modelNames = [s.model for s in allSummaries[1]]
comparisonPlot = plot(title="Test accuracy by approach and model", ylabel="Test accuracy",
                      legend=:bottomleft, size=(900, 550))
for (m, modelName) in enumerate(modelNames)
    plot!(comparisonPlot, approachNames, [modelSummaries[m].testAccuracy for modelSummaries in allSummaries],
          marker=:circle, label=modelName)
end
savefig(comparisonPlot, joinpath(figuresFolder, "final_comparison_test_accuracy.png"))

println("\nAll figures saved in: ", figuresFolder)