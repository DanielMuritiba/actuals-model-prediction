"""Export the monthly actuals used by the forecast PoC to data/actuals.csv.

The query runs inside the local MySQL Docker container through `docker exec`, so no
database driver is needed and the data never leaves this machine. The password is read
from the container's own environment (MYSQL_ROOT_PASSWORD) and is never handled here.

Usage (terminal or Spyder):
    python scripts/exportActuals.py                      # 2010-01-01 to 2019-12-01
    python scripts/exportActuals.py --start 2010-01-01 --end 2021-12-01

Environment overrides: CONTAINER_NAME (default mysql_rds0), SCHEMA_NAME (default all_plano_248).
"""

import argparse
import io
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

projectDir = Path(__file__).resolve().parents[1]
dataDir = projectDir / "data"
outputCsv = dataDir / "actuals.csv"
exportInfoFile = dataDir / "exportInfo.txt"

defaultStartPeriod = "2010-01-01"  # first month in the consolidated table of all_plano_248
defaultEndPeriod = "2019-12-01"

# Monthly actuals per DRE account x unit, exactly as the DRE engine reads them.
# - Source: VPL_DOCUMENTOS_CONSOLIDADOS. For chart 1 it matches the valid documents
#   (VPL_DOCUMENTOS, STATUS='2') cell by cell from 2010 to 2021.
# - Chart of accounts 1 only: chart 1774 runs in parallel over the same documents,
#   so summing both would double count.
# - Data accounts only (TIPO='D'): formula lines are derived from them.
# - Cost center, project and dimension 1 are summed out (granularity is account x unit).
# - entryType keeps normal entries apart from 'RATEIO' and 'ELIMINACAO'; the model filters them.
# - sourceRows counts the consolidated rows behind each value, for audit and lagged features.
actualsQuery = """
SELECT
    C.CONTA AS accountId,
    C.UNIDADE AS unitId,
    DATE_FORMAT(C.COMPETENCIA, '%Y-%m-01') AS period,
    CASE COALESCE(C.TIPO, '') WHEN '' THEN 'NORMAL' ELSE C.TIPO END AS entryType,
    SUM(C.VALOR) AS amount,
    COUNT(*) AS sourceRows
FROM VPL_DOCUMENTOS_CONSOLIDADOS C
INNER JOIN VPL_PLANORESULTADO PR
    ON PR.ID = C.CONTA
   AND PR.NIVELZERO = 1
   AND PR.TIPO = 'D'
WHERE C.COMPETENCIA BETWEEN @startPeriod AND @endPeriod
GROUP BY 1, 2, 3, 4
ORDER BY 1, 2, 3, 4;
"""

# Control totals computed in the database with the same filters, to check the export.
controlQuery = """
SELECT COUNT(*) AS sourceRows, SUM(C.VALOR) AS amount
FROM VPL_DOCUMENTOS_CONSOLIDADOS C
INNER JOIN VPL_PLANORESULTADO PR
    ON PR.ID = C.CONTA
   AND PR.NIVELZERO = 1
   AND PR.TIPO = 'D'
WHERE C.COMPETENCIA BETWEEN @startPeriod AND @endPeriod;
"""

actualsDtypes = {
    "accountId": "int64",
    "unitId": "int64",
    "period": "string",
    "entryType": "string",
    "amount": "float64",
    "sourceRows": "int64",
}


def parseArguments() -> argparse.Namespace:
    """Read the export period from the command line, falling back to the PoC defaults."""
    parser = argparse.ArgumentParser(description="Export monthly actuals to data/actuals.csv")
    parser.add_argument("--start", default=defaultStartPeriod, help="first month, YYYY-MM-01")
    parser.add_argument("--end", default=defaultEndPeriod, help="last month, YYYY-MM-01")
    return parser.parse_args()


def validatePeriod(period: str) -> str:
    """Check that a period is a real date on the first day of a month (it is spliced into SQL)."""
    if not re.fullmatch(r"\d{4}-\d{2}-01", period):
        raise ValueError(f"invalid period, expected YYYY-MM-01: {period}")
    datetime.strptime(period, "%Y-%m-%d")
    return period


def runQuery(query: str, containerName: str, schemaName: str,
             startPeriod: str, endPeriod: str) -> pd.DataFrame:
    """Run a query inside the MySQL container and return its result as a DataFrame.

    The session variables @startPeriod and @endPeriod are set before the query.
    Raises RuntimeError when mysql fails, with its error message (never the password).
    """
    sessionVariables = f"SET @startPeriod = '{startPeriod}', @endPeriod = '{endPeriod}';\n"
    mysqlCommand = f'mysql -uroot -p"$MYSQL_ROOT_PASSWORD" --batch --raw {schemaName}'
    result = subprocess.run(
        ["docker", "exec", "-i", containerName, "sh", "-c", mysqlCommand],
        input=sessionVariables + query,
        capture_output=True,
        text=True,
    )
    errorLines = [line for line in result.stderr.splitlines() if "password" not in line.lower()]
    if result.returncode != 0:
        raise RuntimeError("mysql failed: " + " | ".join(errorLines))
    return pd.read_csv(io.StringIO(result.stdout), sep="\t", na_values=["NULL"])


def checkActuals(actuals: pd.DataFrame, controlTotals: pd.DataFrame,
                 startPeriod: str, endPeriod: str) -> None:
    """Stop the export if the extracted data is empty, inconsistent or does not match the database."""
    keyColumns = ["accountId", "unitId", "period", "entryType"]
    if actuals.empty:
        raise ValueError("the query returned no rows")
    if actuals.isna().any().any():
        raise ValueError("null values in the export: " + str(actuals.isna().sum().to_dict()))
    if actuals.duplicated(keyColumns).any():
        raise ValueError("duplicated account x unit x period x entryType keys")
    if not actuals["period"].str.endswith("-01").all():
        raise ValueError("periods outside the first day of the month")
    if actuals["period"].min() < startPeriod or actuals["period"].max() > endPeriod:
        raise ValueError("periods outside the requested range")

    expectedRows = int(controlTotals.loc[0, "sourceRows"])
    expectedAmount = round(float(controlTotals.loc[0, "amount"]), 2)
    exportedAmount = round(float(actuals["amount"].sum()), 2)
    if int(actuals["sourceRows"].sum()) != expectedRows:
        raise ValueError(f"source rows {actuals['sourceRows'].sum()} differ from the database {expectedRows}")
    if abs(exportedAmount - expectedAmount) > 0.01:
        raise ValueError(f"total amount {exportedAmount} differs from the database {expectedAmount}")


def printSummary(actuals: pd.DataFrame) -> None:
    """Print rows, accounts, units and total per year, plus the entry type split."""
    year = actuals["period"].str[:4].rename("year")
    summary = actuals.groupby(year).agg(
        rows=("amount", "size"),
        months=("period", "nunique"),
        accounts=("accountId", "nunique"),
        units=("unitId", "nunique"),
        totalAmount=("amount", "sum"),
    )
    with pd.option_context("display.float_format", "{:,.2f}".format):
        print(summary.to_string())
    print("entry types:", actuals["entryType"].value_counts().to_dict())


def writeExportInfo(schemaName: str, startPeriod: str, endPeriod: str, rowCount: int) -> None:
    """Write the export metadata, so the CSV can be traced back to how it was produced."""
    exportInfo = {
        "exportedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "exportedBy": "scripts/exportActuals.py",
        "schema": schemaName,
        "startPeriod": startPeriod,
        "endPeriod": endPeriod,
        "rows": rowCount,
    }
    exportInfoFile.write_text("".join(f"{key}={value}\n" for key, value in exportInfo.items()))


def main() -> None:
    """Extract, check and save the actuals CSV."""
    arguments = parseArguments()
    startPeriod = validatePeriod(arguments.start)
    endPeriod = validatePeriod(arguments.end)
    if startPeriod > endPeriod:
        raise ValueError("start period is after end period")

    containerName = os.environ.get("CONTAINER_NAME", "mysql_rds0")
    schemaName = os.environ.get("SCHEMA_NAME", "all_plano_248")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", containerName) or not re.fullmatch(r"\w+", schemaName):
        raise ValueError("invalid container or schema name")

    actuals = runQuery(actualsQuery, containerName, schemaName, startPeriod, endPeriod)
    actuals = actuals.astype(actualsDtypes)
    controlTotals = runQuery(controlQuery, containerName, schemaName, startPeriod, endPeriod)
    checkActuals(actuals, controlTotals, startPeriod, endPeriod)

    dataDir.mkdir(exist_ok=True)
    # amount comes from DECIMAL(14,2) sums, so two decimals keep every value exact
    actuals.to_csv(outputCsv, index=False, float_format="%.2f")
    writeExportInfo(schemaName, startPeriod, endPeriod, len(actuals))

    print(f"{outputCsv.relative_to(projectDir)}: {len(actuals)} rows ({startPeriod} to {endPeriod})")
    printSummary(actuals)


if __name__ == "__main__":
    main()
