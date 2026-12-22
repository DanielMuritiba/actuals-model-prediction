import pandas as pd
from pathlib import Path

from dataset import loadActuals, buildGrid, addFeatures
from evaluation import evaluateYear

projectDir = Path(__file__).resolve().parents[1]
actualsPath = projectDir / "data" / "actuals.csv"
seed = 42
actualKey = ["accountId", "unitId"]

modelHyperParams = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "min_samples_leaf": 400,
    "early_stopping": False,
}

if __name__ == "__main__":
    df = addFeatures(buildGrid(loadActuals(actualsPath), actualKey), actualKey)

    results = []
    result = evaluateYear(df, actualKey, seed, "2018-12-01", modelHyperParams)

    resultsTable = pd.DataFrame([result])
    resultsTable["wapeGain"] = 1 - resultsTable["modelWape"] / resultsTable["naiveWape"]
    print(resultsTable.to_string(index=False))
