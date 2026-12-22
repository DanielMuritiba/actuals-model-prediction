import pandas as pd
from pathlib import Path

from dataset import loadActuals, buildGrid, addFeatures
from evaluation import evaluateYear

projectDir = Path(__file__).resolve().parents[1]
actualsPath = projectDir / "data" / "actuals.csv"
seed = 42
actualKey = ["accountId", "unitId"]

validationCutoffs = ["2015-12-01", "2016-12-01", "2017-12-01"]
testCutoff = "2018-12-01"
modelHyperParams = {}

if __name__ == "__main__":
    df = addFeatures(buildGrid(loadActuals(actualsPath), actualKey), actualKey)

    results = []
    for cutoffDate in validationCutoffs + [testCutoff]:
        result = evaluateYear(df, actualKey, seed, cutoffDate, modelHyperParams)
        result["split"] = "test" if cutoffDate == testCutoff else "validation"
        results.append(result)

    resultsTable = pd.DataFrame(results)
    resultsTable["wapeGain"] = 1 - resultsTable["modelWape"] / resultsTable["naiveWape"]
    print(resultsTable.to_string(index=False))
