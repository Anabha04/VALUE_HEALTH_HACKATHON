"""Shared data-prep and model helpers, used by both training and serving."""
import logging
import re
import warnings

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

log = logging.getLogger(__name__)

ID_PATTERN = re.compile(r"(^|_)id$", re.IGNORECASE)
MAX_CATEGORIES = 100


def detect_target(dev: pd.DataFrame, test: pd.DataFrame, override: str | None = None) -> str:
    """Target = the one column present in dev but absent from test (or TARGET_COL)."""
    if override:
        if override not in dev.columns:
            raise ValueError(f"TARGET_COL '{override}' not in dev columns {list(dev.columns)}")
        return override
    extra = [c for c in dev.columns if c not in test.columns]
    if len(extra) != 1:
        raise ValueError(
            f"Cannot infer target; columns only in dev: {extra}. Set TARGET_COL in .env"
        )
    return extra[0]


def detect_id(test: pd.DataFrame, override: str | None = None) -> str | None:
    """Order-id column used in the predictions file (or ID_COL)."""
    if override:
        return override
    for c in test.columns:
        if c.lower().replace("_", "") in {"orderid", "id"}:
            return c
    return None


def _to_datetime(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def _is_text(s: pd.Series) -> bool:
    return not (
        pd.api.types.is_numeric_dtype(s)
        or pd.api.types.is_bool_dtype(s)
        or pd.api.types.is_datetime64_any_dtype(s)
    )


class Preprocessor:
    """Fit on dev data, then apply identically at train, test and serving time.

    - id-like columns (order_id, rider_id, ...) and the target are dropped
    - text columns that parse as timestamps become <col>_hour and <col>_dow
    - other text columns become fixed-category columns (unseen values -> NaN)
    - everything else is numeric (NaN is handled natively by the model)
    """

    def __init__(self, drop=()):
        self.drop = list(drop)
        self.cols: list[str] = []
        self.datetime_cols: list[str] = []
        self.categories: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        for c in df.columns:
            if c in self.drop or ID_PATTERN.search(c):
                continue
            s = df[c]
            if _is_text(s):
                hinted = any(k in c.lower() for k in ("time", "date"))
                if hinted and _to_datetime(s).notna().mean() > 0.9:
                    self.datetime_cols.append(c)
                elif s.nunique() > MAX_CATEGORIES:
                    log.warning("dropping high-cardinality text column %s", c)
                    continue
                else:
                    self.categories[c] = sorted(s.dropna().astype(str).unique())
            self.cols.append(c)
        return self

    def required_columns(self) -> list[str]:
        return list(self.cols)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        out = pd.DataFrame(index=df.index)
        for c in self.cols:
            s = df[c]
            if c in self.datetime_cols:
                dt = _to_datetime(s)
                out[f"{c}_hour"] = dt.dt.hour
                out[f"{c}_dow"] = dt.dt.dayofweek
            elif c in self.categories:
                vals = s.astype(str).where(s.notna())
                out[c] = pd.Categorical(vals, categories=self.categories[c])
            else:
                out[c] = pd.to_numeric(s, errors="coerce").astype(float)
        return out


def make_model(**overrides) -> HistGradientBoostingRegressor:
    params = dict(
        max_iter=400,
        learning_rate=0.05,
        categorical_features="from_dtype",
        random_state=42,
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(**params)
