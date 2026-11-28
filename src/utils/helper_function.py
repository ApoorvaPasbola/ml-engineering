import numpy as np
import pandas as pd
from sklearn.metrics import  root_mean_squared_error

from utils.model_ploting_util import plot_model


def columns_with_nan(df: pd.DataFrame):
    columns_with_nam = []
    for column in df.columns:
        if df[column].hasnans:
            columns_with_nam.append(column)
    return columns_with_nam

def pipeline_executor(transformer, x_train, y_train):

    transformer.fit(x_train, y_train)

    corrected_data_set = transformer.transform(x_train)

    return pd.DataFrame(corrected_data_set, columns=transformer.get_feature_names_out())


def get_model_metrics(test, prediction, r2_score, logged_evaluation:bool=False):
    df = pd.DataFrame({'Predicted': prediction, 'Actual': test})

    plot_model(df)

    # Kaggle output
    y_pred_clipped = np.clip(prediction, 0, None)
    kaggle_score = 0
    if logged_evaluation:
        kaggle_score = root_mean_squared_error(test, y_pred_clipped)
    else:
        kaggle_score = root_mean_squared_error(np.log1p(test), np.log1p(y_pred_clipped))
    print(f"Kaggle RMSLE Score: {kaggle_score:.5f}")