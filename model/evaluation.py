import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor

featureColumns = [
                    "accountId",
                    "unitId",
                    "month",
                    "rowsLag12",
                    "lag12Scaled",
                    "prevYearMeanScaled",
                    "lastDecemberValuesScaled",
                    "lastQuarterValuesScaled",
                    "lastYearSumMoviment",
                    "monthsSinceMoviment"
                ]

# Separe data by its year and add scale factor for each actual to normalize the target variable
def prepareFold(df, actualKey, cutoffDate):
    limitDate = pd.Timestamp(cutoffDate)
    isTrain = df["period"] <= limitDate
    isEval = (df["period"] > limitDate) & (df["period"] <= limitDate + pd.DateOffset(years=1))

    # Calculate the mean absolute amount for each actual in the training set to use as a scale factor
    trainScale = df.loc[isTrain].groupby(actualKey)["amount"].apply(lambda x: x.abs().mean()).reset_index(name="scale")
    dfLocal = df.merge(trainScale, on=actualKey, how="left")
    dfLocal["scale"] = dfLocal["scale"].fillna(0).replace(0, 1)

    dfLocal["lag12Scaled"] = dfLocal["lag12"] / dfLocal["scale"]
    dfLocal["prevYearMeanScaled"]   = dfLocal["prevYearMean"] / dfLocal["scale"]
    dfLocal["lastDecemberValuesScaled"]   = dfLocal["lastDecember"] / dfLocal["scale"]
    dfLocal["lastQuarterValuesScaled"]    = dfLocal["lastQuarter"] / dfLocal["scale"]
    # Variation from the same period last year scaled
    dfLocal["targetAmount"] = (dfLocal["amount"] - dfLocal["lag12"]) / dfLocal["scale"]

    #  Model only accepts y values that are not null
    isFit = isTrain & dfLocal["lag12"].notnull()
    return dfLocal, isFit, isEval

# Train a histogram-based gradient boosting model using the training data and sample weights
def trainModel(xTrain, yTrain, modelHyperParams, sampleWeight, seed):
    model = HistGradientBoostingRegressor(**modelHyperParams, loss="absolute_error", random_state=seed)
    model.fit(xTrain, yTrain, sample_weight=sampleWeight)
    return model

# Prediction was made on a scale, so we need to unscale back to normal values
def reconstructPrediction(scaledPrediction, lag12, scale):
    return lag12.fillna(0) + (scaledPrediction * scale)

# Compute the evaluation metrics for the model and naive predictions
def computeMetrics(yTrue, yPred):
    mae = mean_absolute_error(yTrue, yPred)
    rmse = np.sqrt(mean_squared_error(yTrue, yPred))
    # Calculate the total error divided by the total actuals
    wape = np.sum(np.abs(yTrue - yPred)) / np.sum(np.abs(yTrue))
    return {"mae": mae, "rmse": rmse, "wape": wape}

# Evaluate the model for a specific year, returning the evaluation metrics for both the model and naive predictions
def evaluateYear(df, actualKey, seed, cutoffDate, modelHyperParams):
    dfLocal, isFit, isEval = prepareFold(df, actualKey, cutoffDate)

    # Split the data into training and testing sets
    xTrain = dfLocal.loc[isFit, featureColumns]
    yTrain = dfLocal.loc[isFit, "targetAmount"]
    fitWeight = dfLocal.loc[isFit, "scale"]
    xEval = dfLocal.loc[isEval, featureColumns]
    yEval = dfLocal.loc[isEval, "amount"]

    model = trainModel(xTrain, yTrain, modelHyperParams, fitWeight, seed)
    prediction = reconstructPrediction(model.predict(xEval), dfLocal.loc[isEval, "lag12"], dfLocal.loc[isEval, "scale"])
    naivePrediction = dfLocal.loc[isEval, "lag12"].fillna(0)

    modelMetrics = computeMetrics(yEval, prediction)
    naiveMetrics = computeMetrics(yEval, naivePrediction)
    return {
        "cutoffDate": cutoffDate,
        "modelMae": modelMetrics["mae"],
        "naiveMae": naiveMetrics["mae"],
        "modelRmse": modelMetrics["rmse"],
        "naiveRmse": naiveMetrics["rmse"],
        "modelWape": modelMetrics["wape"],
        "naiveWape": naiveMetrics["wape"],
    }
