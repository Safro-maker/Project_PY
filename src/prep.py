"""Подготовка данных о санитарных проверках в Чикаго."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


NUM = ["latitude", "longitude"]
CAT = ["facility_type", "risk", "weekday", "is_repeat", "risk_missing"]
FEATURES = {
    "weekday": "День недели визита из inspection_date",
    "is_repeat": "Повторная проверка по записи Re-Inspection в inspection_type",
    "risk_missing": "Уровень риска не указан в исходных данных"
}
RESULTS = ["pass", "fail", "pass w/ conditions", "no entry", "not ready", "out of business"]
REQUIRED = ["inspection_id", "facility_type", "risk", "inspection_type",
            "inspection_date", "results", "city", "state", "zip",
            "dba_name", "address", "aka_name", "license_", "violations", "location"] + NUM


def load_data(source):
    """Прочитать первый лист книги Excel."""
    return pd.read_excel(source, na_values=["N/A", "NULL", "?"], engine="openpyxl")


def validate(df):
    """Проверить структуру таблицы и числовые поля."""
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Нет столбцов {sorted(missing)}")
    if df.empty:
        raise ValueError("Таблица пуста")

    df = df.copy()
    for col in ["inspection_id", "license_"] + NUM:
        values = df[col].astype("string").str.strip().str.replace(",", ".", regex=False)
        try:
            df[col] = pd.to_numeric(values.replace("", pd.NA), errors="raise").astype(float)
        except ValueError as error:
            raise ValueError(f"В столбце {col} ожидаются числа") from error
        if np.isinf(df[col]).any():
            raise ValueError(f"Бесконечное значение в {col}")

    ids = df["inspection_id"]
    if ids.isna().any() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError("Номер проверки должен быть целым положительным числом")
    df["inspection_id"] = pd.to_numeric(ids, downcast="integer")
    return df


def fix_types(df):
    """Привести строки, почтовые индексы и даты к единому формату."""
    df = df.copy()
    for col in ["facility_type", "risk", "inspection_type", "results", "city",
                "state", "dba_name", "aka_name", "address"]:
        df[col] = df[col].astype("string").str.strip().str.lower().replace("", pd.NA)

    df["state"] = df["state"].replace({"illinois": "il", "il.": "il"})
    df["city"] = df["city"].replace("chicago, il", "chicago")
    df["risk"] = df["risk"].replace({
        "risk 1 (high)": "high", "risk 1": "high",
        "risk 2 (medium)": "medium", "risk 2": "medium",
        "risk 3 (low)": "low", "risk 3": "low"
    })
    unknown = set(df["results"].dropna()) - set(RESULTS)
    if unknown:
        raise ValueError(f"Неизвестные результаты проверки {sorted(unknown)}")

    code = df["zip"].astype("string").str.extract(r"(\d{5})", expand=False)
    df["zip"] = code.replace(["00000", "99999"], pd.NA)

    # В записях с точками первым идёт день, а с косой чертой — месяц.
    dates = df["inspection_date"].astype("string").str.strip()
    dates = dates.str.replace(r"^(\d{2})\.(\d{2})\.(\d{4})$", r"\3-\2-\1", regex=True)
    df["inspection_date"] = pd.to_datetime(dates, format="mixed", errors="coerce")
    for col in ["risk", "facility_type", "inspection_type", "results"]:
        df[col] = df[col].astype("category")
    return df


def remove_duplicates(df):
    """Оставить одну запись на проверку, не смешивая разные визиты."""
    if (df.groupby("inspection_id")["results"].nunique() > 1).any():
        raise ValueError("У одной проверки указаны разные результаты")
    return df.drop_duplicates().sort_values("results", kind="stable").drop_duplicates(
        subset="inspection_id").sort_index().reset_index(drop=True)


def handle_missing(df):
    """Исключить строки без цели и отметить пропуски риска до импутации."""
    df = df.dropna(subset=["results"]).copy()
    if df.empty:
        raise ValueError("Нет записей с известным результатом проверки")
    df["risk_missing"] = np.where(df["risk"].isna(), "yes", "no")
    return df


def outlier_masks(df):
    """Сравнить два статистических критерия для каждой координаты."""
    x = df[NUM]
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1
    by_iqr = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    z = (x - x.mean()) / x.std()
    return by_iqr, z.abs() > 3


def invalid_values(df):
    """Найти координаты за пределами района Чикаго и неправдоподобные даты."""
    limits = {"latitude": (41.6, 42.05), "longitude": (-87.95, -87.5),
              "inspection_date": ("2010-01-01", pd.Timestamp.today().normalize())}
    flags = pd.DataFrame(index=df.index)
    for col, (left, right) in limits.items():
        flags[col] = df[col].notna() & ~df[col].between(left, right)
    return flags


def handle_outliers(df):
    """Убрать ошибочные значения, сохранив остальные данные визита."""
    df = df.copy()
    flags = invalid_values(df)
    for col in flags:
        df[col] = df[col].mask(flags[col])
    return df


def add_features(df):
    """Выделить день недели и признак повторной проверки."""
    df = df.copy()
    df["weekday"] = df["inspection_date"].dt.day_name()
    repeat = df["inspection_type"].astype("string").str.contains("re-inspection", regex=False)
    df["is_repeat"] = repeat.map({True: "yes", False: "no"})
    return df


def clean(df):
    """Выполнить все шаги, не требующие обучения на данных."""
    return (df.pipe(validate)
              .pipe(fix_types)
              .pipe(remove_duplicates)
              .pipe(handle_missing)
              .pipe(handle_outliers)
              .pipe(add_features))


def build_preprocessor():
    """Создать конвейеры для числовых и категориальных признаков."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", RobustScaler())
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)])


def split_data(df):
    """Разделить визиты случайно с сохранением долей классов, когда это возможно."""
    X = df[NUM + CAT].copy()
    for col in CAT:
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    y = df["results"].astype(str)
    if len(y) < 2:
        raise ValueError("Для разбиения нужны хотя бы две проверки")
    counts = y.value_counts()
    n_test = int(np.ceil(len(y) * 0.2))
    stratify = y if counts.min() >= 2 and len(counts) <= n_test else None
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def prepare_data(df):
    """Обучить преобразования на train и вернуть подписанные таблицы."""
    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor()
    train = preprocessor.fit_transform(X_train)
    test = preprocessor.transform(X_test)
    names = preprocessor.get_feature_names_out()
    return (pd.DataFrame(train, columns=names), pd.DataFrame(test, columns=names),
            y_train.reset_index(drop=True), y_test.reset_index(drop=True), preprocessor)
