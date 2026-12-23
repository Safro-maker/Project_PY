"""Отчёт о качестве данных и подготовка выборок для классификации."""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if __package__:
    from . import prep
else:
    import prep


def quality(df):
    """Сопоставить качество одних и тех же исходных полей до и после очистки."""
    data = df[prep.REQUIRED]
    typed = prep.fix_types(prep.validate(data))
    iqr, z = prep.outlier_masks(typed)
    return pd.DataFrame({
        "Строк": [len(data)],
        "Столбцов": [data.shape[1]],
        "Пропусков": [data.isna().sum().sum()],
        "Пропуски, %": [round(data.isna().mean().mean() * 100, 2)],
        "Полных дублей": [data.duplicated().sum()],
        "Повторов ID": [data["inspection_id"].duplicated().sum()],
        "Строк с выбросами IQR": [iqr.any(axis=1).sum()],
        "Строк с выбросами z": [z.any(axis=1).sum()],
        "Строк с ошибками координат или дат": [prep.invalid_values(typed).any(axis=1).sum()]
    })


def summary_table(df):
    """Посчитать число визитов для каждого исхода и уровня риска."""
    data = df.copy()
    data["risk"] = data["risk"].astype("string").fillna("unknown")
    counts = data.groupby("results", observed=True).agg(visits=("inspection_id", "size"))
    counts["percent"] = (counts["visits"] / len(data) * 100).round(2)
    by_risk = data.pivot_table(index="results", columns="risk", values="inspection_id",
                               aggfunc="size", fill_value=0, observed=True)
    return counts.join(by_risk.add_prefix("risk_")).sort_values("visits", ascending=False).reset_index()


def plot_data(raw, df, name):
    """Построить один график для ноутбука или отчёта."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if name == "missing":
        missing = raw.isna().mean().mul(100).sort_values().tail(10)
        missing.plot.barh(ax=ax, color="steelblue")
        ax.set(title="Пропуски в исходной таблице", xlabel="Доля пустых ячеек, %")
    elif name == "results":
        df["results"].value_counts().sort_values().plot.barh(ax=ax, color="teal")
        ax.set(title="Результаты визитов", xlabel="Количество проверок", ylabel="")
    elif name == "facilities":
        df["facility_type"].value_counts().head(7).sort_values().plot.barh(ax=ax, color="steelblue")
        ax.set(title="Наиболее частые типы заведений", xlabel="Количество визитов", ylabel="")
    elif name == "longitude":
        sns.histplot(data=df, x="longitude", bins=25, color="teal", ax=ax)
        ax.set(title="Распределение долготы после очистки", xlabel="Долгота, °", ylabel="Количество")
    elif name == "correlation":
        sns.heatmap(df[prep.NUM].corr(), annot=True, fmt=".2f", cmap="vlag",
                    vmin=-1, vmax=1, center=0, ax=ax)
        ax.set_title("Корреляция координат по Пирсону")
    elif name == "risk":
        table = pd.crosstab(df["risk"], df["results"], normalize="index")
        if not table.empty:
            sns.heatmap(table, annot=True, fmt=".1%", cmap="Blues", ax=ax, cbar=False)
        ax.set(title="Доли исходов внутри каждого уровня риска", xlabel="Исход", ylabel="Риск")
        ax.tick_params(axis="x", labelrotation=20)
    else:
        raise ValueError(f"Неизвестный график {name}")
    fig.tight_layout()
    return fig


def make_report(source, target):
    """Сохранить отчёт, графики, чистые данные, выборки и препроцессор."""
    raw = prep.load_data(source)
    df = prep.clean(raw)
    X_train, X_test, y_train, y_test, processor = prep.prepare_data(df)
    summary = summary_table(df)
    features = pd.DataFrame(prep.FEATURES.items(), columns=["Признак", "Описание"])
    out = Path(target)
    out.mkdir(parents=True, exist_ok=True)

    sheets = {"quality_before": quality(raw), "quality_after": quality(df),
              "summary": summary, "features": features}
    with pd.ExcelWriter(out / "report.xlsx", engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
            sheet = writer.sheets[name]
            for cells in sheet.columns:
                width = max(len(str(cell.value)) for cell in cells)
                sheet.column_dimensions[cells[0].column_letter].width = width + 4

    tables = {"summary": summary, "cleaned": df, "X_train": X_train, "X_test": X_test,
              "y_train": y_train, "y_test": y_test}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    joblib.dump(processor, out / "preprocessor.joblib")

    for name in ["missing", "results", "facilities", "longitude", "correlation", "risk"]:
        fig = plot_data(raw, df, name)
        fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"Готово! Отчёт сохранён в {out.resolve()}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Запуск: python src/report.py data/raw/data_dirty.xlsx reports")
    make_report(sys.argv[1], sys.argv[2])
