import pandas as pd
from sklearn.model_selection import train_test_split

from src.constants.DATA import URI



def prepare_data():
    process_data(URI.TRAIN.value, "train_data")
    process_data(URI.TEST_DATA.value, "test_data")

def process_data(uri, name):
    df = pd.read_csv(uri)

    output_dir = URI.Processed_Data.value
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        output_dir / f"{name}.parquet",
        index=False
    )


def get_outlier_mask(
    df: pd.DataFrame,
    constraints: list[dict[str, object]],
    inclusive: bool = True,
    drop_na: bool = False,
) -> pd.Series:
    """Return a boolean Series where True means the row passes all max constraints."""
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

    return mask


def get_train_test_data(
    outlier_constraints: list[dict[str, object]] | None = None,
):
    # Read labeled training data
    train = pd.read_parquet(URI.Processed_Data.value / "train_data.parquet")

    # Read original Kaggle test data only for IDs (never filtered)
    kaggle_test = pd.read_parquet(URI.Processed_Data.value / "test_data.parquet")
    test_ids = kaggle_test["Id"].copy()

    # Remove identifiers from training features
    train = train.drop(columns=["Id"])

    # Separate features and target
    X = train.drop(columns=["SalePrice"])
    Y = train["SalePrice"]

    # Split ONLY the labelled training data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42,
    )

    # Filter ONLY X_train and Y_train; X_test and Y_test stay untouched
    if outlier_constraints:
        print("outlier constraints:")
        keep_mask = get_outlier_mask(X_train, outlier_constraints)
        X_train = X_train.loc[keep_mask].copy()
        Y_train = Y_train.loc[keep_mask].copy()
    return train, X_train, Y_train, X_test, Y_test, test_ids

def get_kaggle_test_data():
    test = pd.read_parquet(
        URI.Processed_Data.value / "test_data.parquet"
    )

    test_ids = test["Id"].copy()
    X_kaggle = test.drop(columns=["Id"])
    print(X_kaggle.shape)
    return X_kaggle, test_ids