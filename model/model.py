import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor

projectDir = Path(__file__).resolve().parents[1]
df = pd.read_csv(projectDir / "data" / "actuals.csv", parse_dates=["period"])
seed = 42

df = df[df["entryType"] == "NORMAL"]
df["accountId"] = df["accountId"].astype("category")
df["unitId"] = df["unitId"].astype("category")

actualKey = ["accountId", "unitId"]

allPeriods = pd.DataFrame({"period": pd.date_range(start=df["period"].min(), end=df["period"].max(), freq="MS")})
firstPeriodKey = (df.groupby(actualKey, as_index=False)["period"].min()
                    .rename(columns={"period": "firstPeriod"}))

# Fill in missing periods for each actual, starting from the first period for that actual
grid = firstPeriodKey.merge(allPeriods, how="cross")
grid = grid[grid["period"] >= grid["firstPeriod"]].drop(columns="firstPeriod")

# Merge the grid with the actuals value and fill in missing values with 0
df = grid.merge(df[actualKey + ["period", "amount", "sourceRows"]],
                on=actualKey + ["period"], how="left")
df[["amount", "sourceRows"]] = df[["amount", "sourceRows"]].fillna(0)
df["sourceRows"] = df["sourceRows"].astype(int)

df = df.sort_values(actualKey + ["period"]).reset_index(drop=True)

df["month"] = df["period"].dt.month
df["year"] = df["period"].dt.year

seriesAmount = df.groupby(actualKey)["amount"]
seriesSourceRows = df.groupby(actualKey)["sourceRows"]
seriesMeanAmount = df.groupby(actualKey + ["year"])["amount"].transform("mean")

# Value of actual amount from the same period last year
df["lag12"] = seriesAmount.shift(12)
# Entries from the same period last year
df["rowsLag12"] = seriesSourceRows.shift(12)
# Actual mean amount from the same period last year
df["prevYearMean"] = seriesMeanAmount.groupby([df["accountId"], df["unitId"]]).shift(12)

def evaluateYear(df, actualKey, seed, period):

    limitDate = pd.Timestamp(period)
    trainDf = df["period"] <= limitDate
    testDf = ((df["period"] > limitDate) & (df["period"] <= limitDate + pd.DateOffset(years=1)))

    # Calculate the mean absolute amount for each actual in the training set to use as a scale factor
    trainScale = df.loc[trainDf].groupby(actualKey)["amount"].apply(lambda x: x.abs().mean()).reset_index(name="scale")
    dfLocal = df.merge(trainScale, on=actualKey, how="left")
    dfLocal["scale"] = dfLocal["scale"].fillna(0).replace(0, 1)

    dfLocal["lag12Scaled"] = dfLocal["lag12"] / dfLocal["scale"]
    dfLocal["prevYearMeanScaled"] = dfLocal["prevYearMean"] / dfLocal["scale"]
    # Variation from the same period last year scaled
    dfLocal["targetAmount"] = (dfLocal["amount"] - dfLocal["lag12"])/ dfLocal["scale"]

    #  Model only accepts y values that are not null
    maskedTrain = trainDf & dfLocal["lag12"].notnull()
    maskedScale = dfLocal.loc[maskedTrain, "scale"]

    # Split the data into training and testing sets
    xTrain = dfLocal.loc[maskedTrain].drop(
        columns=["amount",
                    "year", 
                    "lag12", 
                    "scale",
                    "period", 
                    "sourceRows", 
                    "prevYearMean", 
                    "targetAmount", 
                ]
    )
    yTrain = dfLocal.loc[maskedTrain, "targetAmount"]

    xTest = dfLocal.loc[testDf].drop(
        columns=["amount",
                        "year", 
                        "lag12", 
                        "scale",
                        "period", 
                        "sourceRows", 
                        "prevYearMean", 
                        "targetAmount", 
                    ]
    )
    yTest = dfLocal.loc[testDf, "amount"]

    modelRegression = HistGradientBoostingRegressor(loss="absolute_error", random_state=seed)

    modelRegression.fit(xTrain, yTrain, sample_weight=maskedScale)
    scaledPrediction = modelRegression.predict(xTest)
    prediction = dfLocal.loc[testDf, "lag12"].fillna(0) + (scaledPrediction * dfLocal.loc[testDf, "scale"])

    mae = mean_absolute_error(yTest, prediction)
    rmse = np.sqrt(mean_squared_error(yTest, prediction))
    # Calculate the total error divided by the total actuals
    wape = np.sum(np.abs(yTest - prediction)) / np.sum(np.abs(yTest))

    naivePrediction = dfLocal.loc[testDf, "lag12"].fillna(0)
    naiveMae = mean_absolute_error(yTest, naivePrediction)
    naiveRmse = np.sqrt(mean_squared_error(yTest, naivePrediction))
    naiveWape = np.sum(np.abs(yTest - naivePrediction)) / np.sum(np.abs(yTest))

    print('\nPeriod:', period)
    print('MAE model:', mae, '| MAE naive:', naiveMae)
    print('RMSE model:', rmse, '| RMSE naive:', naiveRmse)
    print('WAPE model:', wape, '| WAPE naive:', naiveWape)

periodBackTest = ["2015-12-01", "2016-12-01", "2017-12-01", "2018-12-01"]
for period in periodBackTest:
    evaluateYear(df, actualKey, seed, period)