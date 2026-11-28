from typing import TypedDict


class FilterRule(TypedDict):
    col: str
    max: int

filtering_data: list[FilterRule] = [
    {"col": "MasVnrArea", "max": 1200},
    {"col": "LotFrontage", "max": 200},
    {"col": "LotArea", "max": 100000},
    {"col": "BsmtFinSF1", "max": 3000},
    {"col": "BsmtFinSF2", "max": 3000},
    {"col": "1stFlrSF", "max": 4000},
    {"col": "2ndFlrSF", "max": 1700},
    {"col": "TotalBsmtSF", "max": 4000},
    {"col": "GrLivArea", "max": 4000},
    {"col": "GarageArea", "max": 1300},
    {"col": "WoodDeckSF", "max": 800},
    {"col": "OpenPorchSF", "max": 450},
    {"col": "EnclosedPorch", "max": 450},
]


import pandas as pd

def remove_max_outliers(
    df: pd.DataFrame,
    constraints: list[dict[str, object]],
    inclusive: bool = True,
    drop_na: bool = False,
) -> pd.DataFrame:
    """
    Filter out rows where constrained columns exceed their allowed maximum.

    Args:
        df: Input DataFrame.
        constraints: List of dicts with keys "col" (str) and "max" (int/float).
        inclusive: If True, values equal to `max` are kept (col <= max).
                   If False, values must be strictly less than `max` (col < max).
        drop_na: If True, also drop rows where a constrained column is NaN.
    """
    mask = pd.Series(True, index=df.index)

    for rule in constraints:
        col = rule["col"]
        max_val = rule["max"]

        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")

        series = df[col]
        within_limit = series.le(max_val) if inclusive else series.lt(max_val)

        if not drop_na:
            within_limit = within_limit | series.isna()

        mask &= within_limit

    return df.loc[mask].copy()