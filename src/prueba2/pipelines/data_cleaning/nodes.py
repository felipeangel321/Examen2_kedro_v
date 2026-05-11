import pandas as pd
from typing import List
from sklearn.impute import KNNImputer
import logging
logger = logging.getLogger(__name__)

##Funcion para eliminar columnas con datos irrelevantes
def drop_columns(data: pd.DataFrame, columns_to_drop: list) -> pd.DataFrame:
    existing_cols = [c for c in columns_to_drop if c in data.columns]
    logger.info(f"Eliminando columnas: {existing_cols}")
    return data.drop(columns=existing_cols)

##Funcion para imputar por knn las columnas numericas con nulos
def impute_numerical_knn(df: pd.DataFrame, numerical_cols_impute: List[str]) -> pd.DataFrame:
    imputer = KNNImputer(n_neighbors=5)
    df[numerical_cols_impute] = imputer.fit_transform(df[numerical_cols_impute])
    return df


##Funcion para imputar por "Unknown" los datos faltantes en la coulmna Parent_Education_Level
def impute_categorical_unknown(df: pd.DataFrame, categorical_cols_impute: List[str]) -> pd.DataFrame:
    for col in categorical_cols_impute:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    return df