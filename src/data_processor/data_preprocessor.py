
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

ordinal_columns = {
    "Utilities" : ["AllPub","NoSewr","NoSeWa","ELO","NA"],
    "OverallQual": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    "OverallCond": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    "ExterQual": ["Ex","Gd","TA","Fa","Po"],
    "ExterCond": ["Ex","Gd","TA","Fa","Po"],
    "BsmtQual": ["Ex","Gd","TA","Fa","Po","NA"],
    "BsmtCond": ["Ex","Gd","TA","Fa","Po","NA"],
    "BsmtExposure": ["Gd","Av","Mn","No","NA"],
    "BsmtFinType1": ["GLQ", "ALQ", "BLQ", "Rec", "LwQ", "Unf", "NA"],
    "BsmtFinType2": ["GLQ", "ALQ", "BLQ", "Rec", "LwQ", "Unf", "NA"],
    "HeatingQC": ["Ex","Gd","TA","Fa","Po"],
    "KitchenQual": ["Ex","Gd","TA","Fa","Po","NA"],
    "Functional": [ "Typ","Min1","Min2","Mod","Maj1","Maj2","Sev","Sal","NA"],
    "FireplaceQu": ["Ex","Gd","TA","Fa","Po","NA"],
    "GarageFinish": ["Fin","RFn","Unf","NA"],
    "GarageQual": ["Ex","Gd","TA","Fa","Po","NA"],
    "GarageCond": ["Ex","Gd","TA","Fa","Po","NA"],
    "PoolQC": ["Ex","Gd","TA","Fa","NA"],
    "Fence": [ "GdPrv","MnPrv","GdWo","MnWw","NA"]
}
nominal_columns = [
    "MSZoning","MSSubClass","Street", "Alley", "LotShape","LandContour","LotConfig",
    "LandSlope","Electrical","MiscFeature","Neighborhood","Exterior1st", "Exterior2nd","Condition1","Condition2",
    "BldgType","HouseStyle","RoofStyle", "RoofMatl","Foundation",
    "Heating","CentralAir", "GarageType", "PavedDrive","SaleType","SaleCondition","MasVnrType"
]


def ordinal_pipeline(column_values):
    return  Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
        ("encoder", OrdinalEncoder(
            categories=[
                values[::-1]
                for values in column_values
            ]
        ))
    ])

def numerical_mean_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean",keep_empty_features=True)),
    ])

def enrichment_pipeline():
    return Pipeline([
        ("enrichment", enrichment_transformer())
    ])

def enrichment_transformer():
    return ColumnTransformer(
        transformers=[
        (
            "imputer_0",
            SimpleImputer(strategy="constant", fill_value=0,keep_empty_features=True
        ),
            ["MasVnrArea",
    "GarageYrBlt",
    "BsmtFullBath",
    "BsmtHalfBath",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "TotalBsmtSF",
    "GarageArea",
    "BsmtUnfSF",
    "GarageCars"],

        ),
        (
            "imputer_NA",
            SimpleImputer(strategy="constant", fill_value="NA",keep_empty_features=True),
            ["Alley","MasVnrType","BsmtQual", "BsmtCond","BsmtExposure","BsmtFinType1",
             "BsmtFinType2","FireplaceQu","GarageType","GarageFinish","GarageQual",
             "GarageCond","PoolQC","Fence","MiscFeature"]
        ),
        (
            "imputer_mix",
            SimpleImputer(strategy="constant", fill_value="Mix",keep_empty_features=True),
            ["Electrical"],
        ),
        (
            "numerical_mean",
            numerical_mean_pipeline(),
            ["LotFrontage"]
        )
    ],
        remainder="passthrough",
        verbose_feature_names_out=False
    )

def transformation_pipeline():
    return Pipeline([
        ("enrichment", enrichment_transformer()),
        ("feature_transformation", feature_transformer()),
    ]).set_output(transform="pandas")

def feature_transformer():
    return ColumnTransformer(
        transformers=[
            (
                "ordinal", # values which have some order
                ordinal_pipeline(ordinal_columns.values()),
                list(ordinal_columns.keys())
            ),
            (
                "nominal", # values which have no order and are categorical
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                nominal_columns
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False
    )

numerical_columns = ["MasVnrArea","LotFrontage","LotArea",
                  "BsmtFinSF1","BsmtFinSF2","TotalBsmtSF","1stFlrSF","2ndFlrSF",
                  "GrLivArea","GarageArea","WoodDeckSF","OpenPorchSF",
                  "EnclosedPorch","MiscVal","PoolArea","ScreenPorch","3SsnPorch",
                     "LowQualFinSF","GarageYrBlt","YearBuilt","YearRemodAdd","YrSold","BsmtUnfSF","TotRmsAbvGrd","BedroomAbvGr",
                     "FullBath","BsmtFullBath", "BsmtHalfBath", "KitchenAbvGr", "Fireplaces", "GarageCars", "MoSold"
                     ]

def scaling_pipeline(scaler):
    return ColumnTransformer(
        transformers=[
        (
            "numerical_scaling",
            scaler,
            numerical_columns
        )
    ],
    remainder = "passthrough",
    verbose_feature_names_out = False

)

def pre_processing_pipeline():
    return Pipeline([
        ("enrichment", enrichment_transformer()),
        ("scaling", scaling_pipeline(StandardScaler())),
        ("feature_transformation", feature_transformer()),
    ]).set_output(transform="pandas")


# General Pipelines

def generic_model_pipeline(model, scaling) -> Pipeline:
    if scaling:
        return Pipeline([
            ("enrichment", enrichment_transformer()),
            ("scaling", scaling_pipeline(StandardScaler())),
            ("feature_transformation", feature_transformer()),
            ("model", model)
        ]).set_output(transform="pandas")
    else:
        return Pipeline([
            ("enrichment", enrichment_transformer()),
            ("feature_transformation", feature_transformer()),
            ("training", model),
        ]).set_output(transform="pandas")