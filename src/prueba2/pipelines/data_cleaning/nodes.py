import pandas as pd
from typing import List
from sklearn.impute import KNNImputer
import logging

logger = logging.getLogger(__name__)


def drop_columns(data: pd.DataFrame, columns_to_drop: list) -> pd.DataFrame:
    # Student_ID, First_Name, Last_Name, Email son identificadores sin correlación
    # con Grade ni Total_Score — incluirlos introduciría ruido, no información.
    existing_cols = [c for c in columns_to_drop if c in data.columns]
    logger.info(f"Eliminando columnas: {existing_cols}")
    return data.drop(columns=existing_cols)


def impute_categorical_unknown(df: pd.DataFrame, categorical_cols_impute: List[str]) -> pd.DataFrame:
    # Parent_Education_Level fue diagnosticada como MCAR en el EDA (NB01):
    # ninguna variable numérica ni categórica tiene correlación significativa
    # con la ausencia (todos p > 0.05). Se asigna 'Unknown' en lugar de imputar
    # la moda para preservar la información de ausencia como categoría propia,
    # evitando introducir sesgo hacia la clase más frecuente.
    for col in categorical_cols_impute:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    return df
