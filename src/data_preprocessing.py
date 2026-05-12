"""
Utilidades de preprocesamiento para el pipeline de ML de rendimiento estudiantil.
Versión standalone importable desde notebooks, equivalente a los nodos Kedro.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer

RANDOM_STATE = 42

COLUMNS_TO_DROP = ["Student_ID", "First_Name", "Last_Name", "Email"]
NUMERICAL_COLS_IMPUTE = ["Assignments_Avg", "Attendance (%)"]
CATEGORICAL_COLS_IMPUTE = ["Parent_Education_Level"]
NUMERICAL_COLS_SCALE = [
    "Midterm_Score", "Final_Score", "Assignments_Avg", "Quizzes_Avg",
    "Projects_Score", "Total_Score", "Attendance (%)", "Study_Hours_per_Week",
    "Sleep_Hours_per_Night", "Stress_Level (1-10)", "score_gap", "study_efficiency",
]
INCOME_MAP = {"Low": 0, "Medium": 1, "High": 2}
OHE_COLS = ["Gender", "Department", "Parent_Education_Level"]
BINARY_COLS = ["Extracurricular_Activities", "Internet_Access_at_Home"]


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Carga un CSV desde la ruta indicada.

    Args:
        filepath: Ruta al archivo CSV.

    Returns:
        DataFrame con los datos cargados.

    Raises:
        FileNotFoundError: Si el archivo no existe en la ruta indicada.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
    return pd.read_csv(path, encoding="utf-8")


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina columnas identificadoras que no aportan valor predictivo.

    Las columnas eliminadas están definidas en COLUMNS_TO_DROP
    (Student_ID, First_Name, Last_Name, Email).

    Args:
        df: DataFrame con los datos originales.

    Returns:
        DataFrame sin las columnas identificadoras.
    """
    cols = [c for c in COLUMNS_TO_DROP if c in df.columns]
    return df.drop(columns=cols)


def impute_numerical(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """
    Imputa valores faltantes en columnas numéricas usando KNN.

    Se usa KNNImputer con k=5 vecinos, que estima los valores faltantes
    a partir de los registros más similares en el espacio de features.

    Args:
        df: DataFrame con posibles valores nulos en columnas numéricas.
        n_neighbors: Número de vecinos para KNNImputer (por defecto 5).

    Returns:
        DataFrame con valores nulos imputados en Assignments_Avg y Attendance (%).
    """
    cols = [c for c in NUMERICAL_COLS_IMPUTE if c in df.columns]
    if cols:
        imputer = KNNImputer(n_neighbors=n_neighbors)
        df = df.copy()
        df[cols] = imputer.fit_transform(df[cols])
    return df


def impute_categorical(df: pd.DataFrame, fill_value: str = "Unknown") -> pd.DataFrame:
    """
    Rellena valores nulos en columnas categóricas con una etiqueta placeholder.

    Args:
        df: DataFrame con posibles valores nulos categóricos.
        fill_value: Valor con el que rellenar los nulos (por defecto 'Unknown').

    Returns:
        DataFrame con nulos categóricos reemplazados.
    """
    df = df.copy()
    for col in CATEGORICAL_COLS_IMPUTE:
        if col in df.columns:
            df[col] = df[col].fillna(fill_value)
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera nuevas features a partir de columnas existentes.

    Features creadas:
        - score_gap: diferencia entre nota final y nota de mitad de curso.
        - study_efficiency: puntaje total dividido por horas de estudio semanales (+1).
        - is_high_stress: indicador binario si nivel de estrés supera 7.

    Args:
        df: DataFrame con columnas Final_Score, Midterm_Score,
            Total_Score, Study_Hours_per_Week y Stress_Level (1-10).

    Returns:
        DataFrame con las tres nuevas columnas agregadas.
    """
    df = df.copy()
    df["score_gap"] = df["Final_Score"] - df["Midterm_Score"]
    df["study_efficiency"] = df["Total_Score"] / (df["Study_Hours_per_Week"] + 1)
    df["is_high_stress"] = (df["Stress_Level (1-10)"] > 7).astype(int)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Codifica variables categóricas a formato numérico usando distintas estrategias.

    Estrategias aplicadas:
        - Label Encoding: columnas binarias (Yes/No).
        - Ordinal Encoding: Family_Income_Level (Low=0, Medium=1, High=2).
        - One-Hot Encoding: Gender, Department, Parent_Education_Level.

    Args:
        df: DataFrame con columnas categóricas sin codificar.

    Returns:
        DataFrame con todas las variables categóricas en formato numérico.
    """
    df = df.copy()
    le = LabelEncoder()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    if "Family_Income_Level" in df.columns:
        df["Family_Income_Level"] = df["Family_Income_Level"].map(INCOME_MAP)

    existing_ohe = [c for c in OHE_COLS if c in df.columns]
    if existing_ohe:
        df = pd.get_dummies(df, columns=existing_ohe, drop_first=False)

    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    return df


def scale_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estandariza columnas numéricas con StandardScaler (media=0, desv=1).

    Las columnas escaladas están definidas en NUMERICAL_COLS_SCALE.

    Args:
        df: DataFrame con columnas numéricas en escala original.

    Returns:
        DataFrame con columnas numéricas estandarizadas.
    """
    df = df.copy()
    cols = [c for c in NUMERICAL_COLS_SCALE if c in df.columns]
    scaler = StandardScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte la columna Grade en variable objetivo binaria.

    Criterio: target=1 si Grade en {'A', 'B'} (alto rendimiento),
    target=0 en caso contrario (C, D, F).

    Args:
        df: DataFrame con columna Grade (A-F).

    Returns:
        DataFrame con columna 'target' y sin la columna 'Grade'.
    """
    df = df.copy()
    df["target"] = df["Grade"].apply(lambda x: 1 if x in ["A", "B"] else 0)
    return df.drop(columns=["Grade"])


def full_pipeline(filepath: str) -> pd.DataFrame:
    """
    Ejecuta el pipeline completo de preprocesamiento desde CSV crudo.

    Pasos: carga → eliminar columnas ID → imputar numérico → imputar categórico
           → extraer features → codificar → escalar → crear target.

    Args:
        filepath: Ruta al CSV con datos crudos.

    Returns:
        DataFrame listo para entrenamiento de modelos.
    """
    df = load_raw_data(filepath)
    df = drop_id_columns(df)
    df = impute_numerical(df)
    df = impute_categorical(df)
    df = extract_features(df)
    df = encode_categorical(df)
    df = scale_numerical(df)
    df = create_target(df)
    return df
