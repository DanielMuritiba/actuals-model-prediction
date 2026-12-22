import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from dataset import loadActuals, buildGrid, addFeatures
from evaluation import prepareFold, trainModel, reconstructPrediction, featureColumns
from runModel import actualKey, actualsPath, seed, modelHyperParams, projectDir

cutoffDate = "2018-12-01"
outputDir = projectDir / "charts"

# Colors: slot 1 blue = actual, slot 2 orange = model, neutral gray = naive baseline
actualColor = "#257de0"
modelColor = "#f47230"
naiveColor = "#9c9c9c"
inkColor = "#191919"
mutedColor = "#666666"
gridColor = "#e6e6e6"
seriesColors = {"actual": actualColor, "model": modelColor, "naive": naiveColor}
seriesLabels = {"actual": "Realizado", "model": "Modelo", "naive": "Ingênuo (mesmo mês do ano anterior)"}
shortLabels = {"actual": "Realizado", "model": "Modelo", "naive": "Ingênuo"}

millionFormatter = FuncFormatter(lambda value, _: f"{value / 1e6:,.0f} M")
millionDecimalFormatter = FuncFormatter(lambda value, _: f"{value / 1e6:,.1f} M")
def formatSmartAmount(value, _=None):
    """Format a signed amount using M for millions, k for thousands, so small ticks stay distinct."""
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude >= 1e6:
        return f"{sign}{magnitude / 1e6:g} M"
    if magnitude >= 1e3:
        return f"{sign}{magnitude / 1e3:g} k"
    return f"{sign}{magnitude:g}"


smartFormatter = FuncFormatter(formatSmartAmount)
percentFormatter = FuncFormatter(lambda value, _: f"{value:.0%}")


def buildPredictions(df):
    """Train the model on data up to the cutoff and predict the following year."""
    dfLocal, isFit, isEval = prepareFold(df, actualKey, cutoffDate)
    model = trainModel(dfLocal.loc[isFit, featureColumns], dfLocal.loc[isFit, "targetAmount"],
                       modelHyperParams, dfLocal.loc[isFit, "scale"], seed)
    evalDf = dfLocal.loc[isEval].copy()
    evalDf["actual"] = evalDf["amount"]
    evalDf["model"] = reconstructPrediction(model.predict(evalDf[featureColumns]), evalDf["lag12"], evalDf["scale"])
    evalDf["naive"] = evalDf["lag12"].fillna(0)
    evalDf["absActual"] = evalDf["actual"].abs()
    evalDf["absErrModel"] = (evalDf["actual"] - evalDf["model"]).abs()
    evalDf["absErrNaive"] = (evalDf["actual"] - evalDf["naive"]).abs()
    evalDf["accountId"] = evalDf["accountId"].astype(int)
    evalDf["unitId"] = evalDf["unitId"].astype(int)
    return evalDf


def summarize(evalDf, by):
    """Sum values and compute WAPE of model and naive for each group."""
    summary = evalDf.groupby(by, observed=True)[["actual", "model", "naive", "absActual",
                                                  "absErrModel", "absErrNaive"]].sum()
    summary["wapeModel"] = summary["absErrModel"] / summary["absActual"].replace(0, np.nan)
    summary["wapeNaive"] = summary["absErrNaive"] / summary["absActual"].replace(0, np.nan)
    return summary


def styleAxis(ax, grid="y"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=mutedColor, labelsize=9)
    ax.grid(axis=grid, color=gridColor, linewidth=0.8)
    ax.set_axisbelow(True)


def saveFigure(fig, fileName, title, subtitle, topMargin=0.84):
    if topMargin:
        fig.subplots_adjust(top=topMargin)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=14, fontweight="bold", color=inkColor)
    fig.text(0.01, 0.99 - 0.045, subtitle, ha="left", va="top", fontsize=10, color=mutedColor)
    fig.savefig(outputDir / fileName, dpi=130, facecolor="white", bbox_inches="tight")

def totalWape(evalDf):
    return (evalDf["absErrModel"].sum() / evalDf["absActual"].sum(),
            evalDf["absErrNaive"].sum() / evalDf["absActual"].sum())


def chartMonthlyTotal(evalDf):
    """Monthly total of actual vs model vs naive, plus the monthly aggregate bias."""
    monthly = evalDf.groupby("period")[["actual", "model", "naive"]].sum()
    fig, (axTop, axBottom) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                          gridspec_kw={"height_ratios": [3, 1.4]})
    for name in ["actual", "model", "naive"]:
        axTop.plot(monthly.index, monthly[name], color=seriesColors[name], linewidth=2.2 if name != "naive" else 1.6,
                   label=seriesLabels[name], marker="o", markersize=4, linestyle="-" if name != "naive" else "--")
    axTop.yaxis.set_major_formatter(millionFormatter)
    axTop.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    styleAxis(axTop)

    # Aggregate error per month: positive means the model forecast above the actual
    bias = monthly["model"] - monthly["actual"]
    axBottom.bar(monthly.index, bias, width=18, color=modelColor)
    axBottom.axhline(0, color="#bbbbbb", linewidth=1)
    axBottom.yaxis.set_major_formatter(millionFormatter)
    axBottom.set_ylabel("Modelo − Realizado", fontsize=9, color=mutedColor)
    axBottom.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    styleAxis(axBottom)

    wapeModel, wapeNaive = totalWape(evalDf)
    saveFigure(fig, "1_total_mensal.png", "Total mensal: modelo vs realizado",
               f"Ano avaliado {int(cutoffDate[:4]) + 1} | WAPE modelo {wapeModel:.1%} vs ingênuo {wapeNaive:.1%} | "
               f"viés anual {(monthly['model'].sum() - monthly['actual'].sum()) / monthly['actual'].abs().sum():+.1%}")


def chartTopGroups(summary, labelFunc, fileName, title, topN=12):
    """Horizontal grouped bars of totals plus WAPE dumbbell for the largest groups by actual value."""
    top = summary.reindex(summary["absActual"].sort_values(ascending=False).head(topN).index)
    labels = [labelFunc(index) for index in top.index][::-1]
    top = top.iloc[::-1]
    positions = np.arange(len(top))
    height = 0.26

    fig, (axLeft, axRight) = plt.subplots(1, 2, figsize=(13, 0.55 * topN + 2.4), sharey=True,
                                          gridspec_kw={"width_ratios": [2.2, 1]})
    for offset, name in zip([height, 0, -height], ["actual", "model", "naive"]):
        axLeft.barh(positions + offset, top[name], height=height * 0.86, color=seriesColors[name],
                    label=shortLabels[name])
    axLeft.set_yticks(positions)
    axLeft.set_yticklabels(labels, fontsize=9, color=inkColor)
    axLeft.xaxis.set_major_formatter(millionFormatter)
    axLeft.set_title("Valor total no ano", loc="left", fontsize=10, color=mutedColor)
    styleAxis(axLeft, grid="x")

    for position, (_, row) in zip(positions, top.iterrows()):
        axRight.plot([row["wapeModel"], row["wapeNaive"]], [position, position], color="#cccccc", linewidth=2, zorder=1)
    axRight.scatter(top["wapeNaive"], positions, color=naiveColor, s=50, zorder=2)
    axRight.scatter(top["wapeModel"], positions, color=modelColor, s=50, zorder=3)
    axRight.xaxis.set_major_formatter(percentFormatter)
    axRight.set_xlim(left=0)
    axRight.set_title("WAPE (menor é melhor)", loc="left", fontsize=10, color=mutedColor)
    styleAxis(axRight, grid="x")

    handles, legendLabels = axLeft.get_legend_handles_labels()
    fig.legend(handles, legendLabels, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.985))
    saveFigure(fig, fileName, title, f"Os {topN} maiores por valor realizado em {int(cutoffDate[:4]) + 1}", topMargin=0.88)


def chartSmallMultiples(evalDf, seriesSummary, fileName, title, topN=6):
    """Monthly lines of actual vs model vs naive for the largest account/unit series."""
    topKeys = list(seriesSummary["absActual"].sort_values(ascending=False).head(topN).index)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, (accountId, unitId) in zip(axes.ravel(), topKeys):
        part = evalDf[(evalDf["accountId"] == accountId) & (evalDf["unitId"] == unitId)].sort_values("period")
        for name in ["actual", "model", "naive"]:
            ax.plot(part["period"], part[name], color=seriesColors[name], linewidth=2 if name != "naive" else 1.3,
                    linestyle="-" if name != "naive" else "--", label=seriesLabels[name])
        row = seriesSummary.loc[(accountId, unitId)]
        ax.set_title(f"Conta {accountId} / Unidade {unitId}", loc="left", fontsize=10, color=inkColor, fontweight="bold")
        ax.set_title(f"WAPE modelo {row['wapeModel']:.0%} | ingênuo {row['wapeNaive']:.0%}", loc="right",
                     fontsize=8.5, color=mutedColor)
        ax.yaxis.set_major_formatter(millionDecimalFormatter)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        styleAxis(ax)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    saveFigure(fig, fileName, title, f"As {topN} maiores séries (conta/unidade) por valor realizado em {int(cutoffDate[:4]) + 1}", topMargin=None)


def chartScatter(seriesSummary, fileName, title):
    """Annual total per series: actual vs model on symmetric log axes, diagonal means perfect forecast."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(seriesSummary["actual"], seriesSummary["model"], s=14, color=modelColor, alpha=0.55, linewidths=0)
    limit = max(seriesSummary["actual"].abs().max(), seriesSummary["model"].abs().max()) * 1.5
    ax.plot([-limit, limit], [-limit, limit], color=inkColor, linewidth=1, linestyle=":")
    ax.set_xscale("symlog", linthresh=1e4)
    ax.set_yscale("symlog", linthresh=1e4)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("Realizado no ano", fontsize=9, color=mutedColor)
    ax.set_ylabel("Previsto pelo modelo no ano", fontsize=9, color=mutedColor)
    ax.xaxis.set_major_formatter(smartFormatter)
    ax.yaxis.set_major_formatter(smartFormatter)
    # Label only the three largest series, alternating offsets to avoid overlap
    offsets = [(10, 8), (8, -14), (8, 6)]
    for offset, (key, row) in zip(offsets, seriesSummary.sort_values("absActual", ascending=False).head(3).iterrows()):
        ax.annotate(f"Conta {key[0]} / Unid. {key[1]}", (row["actual"], row["model"]), textcoords="offset points",
                    xytext=offset, fontsize=8.5, color=inkColor)
    styleAxis(ax, grid="both")
    saveFigure(fig, fileName, title, "Cada ponto é uma série conta/unidade | eixos em escala log simétrica | linha pontilhada = previsão perfeita")


def chartErrorBreakdown(evalDf, seriesSummary, fileName, title):
    """WAPE by series size band and by availability of last year's value."""
    ranked = seriesSummary["absActual"].rank(method="first", ascending=False)
    bandNames = ["Top 10", "11 a 50", "51 a 200", "Demais"]
    seriesBand = pd.cut(ranked, [0, 10, 50, 200, np.inf], labels=bandNames)
    bandRows = evalDf.merge(seriesBand.rename("band").reset_index(), on=actualKey)
    bands = bandRows.groupby("band", observed=True)[["absActual", "absErrModel", "absErrNaive"]].sum()
    bands["wapeModel"] = bands["absErrModel"] / bands["absActual"]
    bands["wapeNaive"] = bands["absErrNaive"] / bands["absActual"]
    bands["shareValue"] = bands["absActual"] / bands["absActual"].sum()
    bands["shareError"] = bands["absErrModel"] / bands["absErrModel"].sum()

    withHistory = evalDf["lag12"].notna()
    history = pd.DataFrame({name: evalDf[mask][["absActual", "absErrModel", "absErrNaive"]].sum()
                            for name, mask in [("Com histórico (lag12)", withHistory), ("Sem histórico", ~withHistory)]}).T
    history["wapeModel"] = history["absErrModel"] / history["absActual"]
    history["wapeNaive"] = history["absErrNaive"] / history["absActual"]
    history["shareValue"] = history["absActual"] / history["absActual"].sum()

    fig, (axLeft, axRight) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, table, panelTitle in [(axLeft, bands, "Por tamanho da série (ranking por valor realizado)"),
                                  (axRight, history, "Com e sem valor do mesmo mês do ano anterior")]:
        positions = np.arange(len(table))
        ax.bar(positions - 0.2, table["wapeNaive"], width=0.36, color=naiveColor, label="Ingênuo")
        ax.bar(positions + 0.2, table["wapeModel"], width=0.36, color=modelColor, label="Modelo")
        ax.set_xticks(positions)
        shareText = [f"{name}\n{share:.1%} do valor" for name, share in zip(table.index, table["shareValue"])]
        ax.set_xticklabels(shareText, fontsize=9, color=inkColor)
        ax.yaxis.set_major_formatter(percentFormatter)
        ax.set_title(panelTitle, loc="left", fontsize=10, color=mutedColor)
        for position, value in zip(positions + 0.2, table["wapeModel"]):
            ax.text(position, value, f"{value:.0%}", ha="center", va="bottom", fontsize=8.5, color=inkColor)
        styleAxis(ax)
    axLeft.legend(frameon=False, fontsize=9, loc="upper left")
    saveFigure(fig, fileName, title, "WAPE = soma dos erros absolutos / soma dos valores absolutos realizados (menor é melhor)")


if __name__ == "__main__":
    outputDir.mkdir(exist_ok=True)
    df = addFeatures(buildGrid(loadActuals(actualsPath), actualKey), actualKey)
    evalDf = buildPredictions(df)

    byAccount = summarize(evalDf, "accountId")
    byUnit = summarize(evalDf, "unitId")
    bySeries = summarize(evalDf, actualKey)

    byAccount.to_csv(outputDir / "resumo_por_conta.csv")
    byUnit.to_csv(outputDir / "resumo_por_unidade.csv")
    bySeries.to_csv(outputDir / "resumo_por_conta_unidade.csv")

    chartMonthlyTotal(evalDf)
    chartTopGroups(byAccount, lambda key: f"Conta {key}", "2_por_conta.png", "Desempenho por conta")
    chartTopGroups(byUnit, lambda key: f"Unidade {key}", "3_por_unidade.png", "Desempenho por unidade")
    chartTopGroups(bySeries, lambda key: f"Conta {key[0]} / Unid. {key[1]}", "4_por_conta_unidade.png",
                   "Desempenho por conta e unidade")
    chartSmallMultiples(evalDf, bySeries, "5_series_mensal.png", "Série mensal das maiores contas/unidades")
    chartScatter(bySeries, "6_dispersao_previsto_realizado.png", "Previsto vs realizado por série")
    chartErrorBreakdown(evalDf, bySeries, "7_wape_por_faixa.png", "Onde está o erro do modelo")
    print("Charts saved to", outputDir)
