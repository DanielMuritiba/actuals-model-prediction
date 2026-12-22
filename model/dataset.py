import pandas as pd

# Load csv file and filter for NORMAL (removes RATEIO) entries, converting accountId and unitId to categorical types
def loadActuals(csvPath):
    df = pd.read_csv(csvPath, parse_dates=["period"])
    df = df[df["entryType"] == "NORMAL"]
    df["accountId"] = df["accountId"].astype("category")
    df["unitId"] = df["unitId"].astype("category")
    return df

# Build a grid of all periods for each actual, filling in missing periods with 0 for amount and sourceRows
def buildGrid(df, actualKey):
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

    return df.sort_values(actualKey + ["period"]).reset_index(drop=True)

# Create features for better model performance
def addFeatures(df, actualKey):
    df["month"] = df["period"].dt.month
    df["year"] = df["period"].dt.year
    moveDate = df["period"].where(df["sourceRows"] > 0)

    seriesIndex = df.groupby(actualKey)
    seriesPeriodIndex = df.groupby(actualKey + ["year"])
    seriesAmount        = seriesIndex["amount"]
    seriesSourceRows    = seriesIndex["sourceRows"]
    yearMeanAmount      = seriesPeriodIndex["amount"].transform("mean")

    lastDecemberValues = (df.loc[df["month"] == 12, actualKey + ["year", "amount"]]
                    .assign(year=lambda x: x["year"] + 1)
                    .rename(columns={"amount": "lastDecember"}))

    lastQuarterValues = (df.loc[df["month"].isin([10,11,12]), actualKey + ["year", "amount"]]
                            .groupby(actualKey + ["year"], observed=True)["amount"].mean().reset_index()
                            .assign(year=lambda x: x["year"] + 1)
                            .rename(columns={"amount": "lastQuarter"}))

    lastYearSumMoviment = (df[actualKey + ["year", "sourceRows"]]
                            .groupby(actualKey + ["year"], observed=True)["sourceRows"].sum().reset_index()
                            .assign(year=lambda x: x["year"] + 1)
                            .rename(columns={"sourceRows": "lastYearSumMoviment"}))

    # Value of actual amount from the same period last year
    df["lag12"] = seriesAmount.shift(12)
    # Entries from the same period last year
    df["rowsLag12"]     = seriesSourceRows.shift(12)
    df["prevYearMean"]  = yearMeanAmount.groupby([df["accountId"], df["unitId"]]).shift(12)
    seriesKeys = [df["accountId"], df["unitId"]]
    lastMoviment = moveDate.groupby(seriesKeys, observed=True).ffill()
    monthsSinceMoviment = (df["period"].dt.year - lastMoviment.dt.year) * 12 + df["period"].dt.month - lastMoviment.dt.month
    isDecember = df["month"] == 12
    lastDecemberMonthsSinceMoviment = (df.loc[isDecember, actualKey + ["year"]]
                            .assign(year=lambda x: x["year"] + 1,
                                    monthsSinceMoviment=monthsSinceMoviment[isDecember]))
    df = df.merge(lastDecemberValues, on=actualKey + ["year"], how="left")
    df = df.merge(lastQuarterValues, on=actualKey + ["year"], how="left")
    df = df.merge(lastYearSumMoviment, on=actualKey + ["year"], how="left")
    df = df.merge(lastDecemberMonthsSinceMoviment, on=actualKey + ["year"], how="left")
    return df
