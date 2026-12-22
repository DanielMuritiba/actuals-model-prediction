import pandas as pd
from itertools import product

from dataset import loadActuals, buildGrid, addFeatures
from evaluation import evaluateYear
from runBacktest import actualKey, seed, actualsPath, validationCutoffs

modelHyperParams = {"default": {}}
learningRates = [0.01, 0.05, 0.1]
maxIters = [100, 200, 300]
minSamplesLeafs = [20, 200, 400]

for learningRate, maxIter, minSamplesLeaf in product(learningRates, maxIters, minSamplesLeafs):
    modelHyperParams[f"lr={learningRate} iter={maxIter} leaf={minSamplesLeaf}"] = {
        "learning_rate": learningRate,
        "max_iter": maxIter,
        "min_samples_leaf": minSamplesLeaf,
        "early_stopping": False
    }

if __name__ == "__main__":
    df = addFeatures(buildGrid(loadActuals(actualsPath), actualKey), actualKey)
    results = []
    for label, hyperParams in modelHyperParams.items():
        for cutoffDate in validationCutoffs:
            result = evaluateYear(df, actualKey, seed, cutoffDate, hyperParams)
            result["label"] = label
            results.append(result)

    resultsTable = pd.DataFrame(results)

    tuningTable = resultsTable.pivot(index="label", columns="cutoffDate", values="modelWape")
    tuningTable["mean"] = tuningTable.mean(axis=1)
    tuningTable = tuningTable.sort_values("mean")

    naiveWape = resultsTable.loc[resultsTable["label"] == "default"].set_index("cutoffDate")["naiveWape"]
    naiveWape["mean"] = naiveWape.mean()
    tuningTable.loc["naive"] = naiveWape

    print(tuningTable.to_string())
