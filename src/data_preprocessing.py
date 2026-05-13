"""
Pipeline de preprocesamiento para el dataset de rendimiento estudiantil.
Orden: Limpieza → Ingeniería de Features → Escalado → Imputación → Codificación.

Decisiones técnicas documentadas (basadas en análisis EDA):
  - Escalado: StandardScaler para todas las variables numéricas.
    Justificación: distribuciones simétricas (|skewness| < 0.05), sin outliers
    significativos → StandardScaler es el método correcto.
  - Imputación: SimpleImputer(strategy='most_frequent') para Parent_Education_Level.
    Justificación: mecanismo MCAR confirmado (p > 0.05 en pruebas con todas las
    variables observadas). Porcentaje de nulos: 20.5%.
  - Solo Parent_Education_Level tiene valores faltantes; las variables numéricas
    están completas en este dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

COLUMNS_TO_DROP = ["Student_ID", "First_Name", "Last_Name", "Email"]

NUMERICAL_COLS = [
    "Age", "Attendance (%)", "Midterm_Score", "Final_Score",
    "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score",
    "Total_Score", "Study_Hours_per_Week", "Stress_Level (1-10)", "Sleep_Hours_per_Night",
]

NUMERICAL_COLS_SCALE = [
    "Age", "Attendance (%)", "Midterm_Score", "Final_Score",
    "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score",
    "Total_Score", "Study_Hours_per_Week", "Stress_Level (1-10)", "Sleep_Hours_per_Night",
    "score_gap", "study_efficiency",
]

OHE_COLS = ["Gender", "Department", "Parent_Education_Level"]
BINARY_COLS = ["Extracurricular_Activities", "Internet_Access_at_Home"]
INCOME_MAP = {"Low": 0, "Medium": 1, "High": 2}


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


# ─── PASO 1: LIMPIEZA ────────────────────────────────────────────────────────

def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina columnas identificadoras sin valor predictivo.

    Columnas eliminadas: Student_ID, First_Name, Last_Name, Email.

    Args:
        df: DataFrame original.

    Returns:
        DataFrame sin columnas identificadoras.
    """
    cols = [c for c in COLUMNS_TO_DROP if c in df.columns]
    return df.drop(columns=cols)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina filas duplicadas exactas.

    Args:
        df: DataFrame con posibles duplicados.

    Returns:
        DataFrame sin filas duplicadas.
    """
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    if n_removed > 0:
        print(f"  Duplicados eliminados: {n_removed}")
    return df


# ─── PASO 2: INGENIERÍA DE FEATURES ─────────────────────────────────────────

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera nuevas features a partir de columnas existentes (antes del escalado).

    Features creadas:
        - score_gap: diferencia entre nota final y nota de mitad de curso.
          Captura la evolución del estudiante durante el semestre.
        - study_efficiency: puntaje total por hora de estudio semanal (+1 evita div/0).
          Mide el rendimiento relativo al esfuerzo invertido.
        - is_high_stress: indicador binario si el nivel de estrés supera 7.
          Variable binaria; no requiere escalado.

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


# ─── PASO 3: ESCALADO ────────────────────────────────────────────────────────

def scale_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estandariza columnas numéricas con StandardScaler (media=0, desv=1).

    Justificación técnica:
        Todas las variables numéricas presentan distribuciones simétricas
        (|skewness| < 0.05) y sin outliers significativos según el método IQR.
        En estas condiciones, StandardScaler es el método óptimo ya que los
        estadísticos de media y desviación estándar no se ven distorsionados
        por valores extremos. Se escala ANTES de la imputación para que el
        KNNImputer (si se usara) calcule distancias en espacio normalizado.

    Columnas escaladas: variables numéricas originales + score_gap + study_efficiency.
    La variable is_high_stress es binaria (0/1) y no requiere escalado.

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


# ─── PASO 4: IMPUTACIÓN ──────────────────────────────────────────────────────

def impute_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputa valores faltantes en Parent_Education_Level con la moda.

    Justificación técnica:
        Mecanismo de valores faltantes diagnosticado como MCAR (Missing
        Completely at Random). Tests estadísticos (Point-Biserial para
        numéricas, Chi-Cuadrado para categóricas) mostraron p > 0.05 para
        todas las variables observadas, confirmando que la ausencia es
        independiente del valor de cualquier otra variable.
        Porcentaje de nulos: 20.5% → no se puede eliminar, se imputa.
        Estrategia: most_frequent (moda), apropiada para variables MCAR
        categóricas donde la ausencia no introduce sesgo sistemático.

    Args:
        df: DataFrame con posibles nulos en Parent_Education_Level.

    Returns:
        DataFrame con nulos imputados en Parent_Education_Level.
    """
    df = df.copy()
    if "Parent_Education_Level" in df.columns and df["Parent_Education_Level"].isnull().any():
        imp = SimpleImputer(strategy="most_frequent")
        df[["Parent_Education_Level"]] = imp.fit_transform(df[["Parent_Education_Level"]])
    return df


# ─── PASO 5: CODIFICACIÓN ────────────────────────────────────────────────────

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Codifica variables categóricas a formato numérico.

    Estrategias aplicadas:
        - Label Encoding: columnas binarias Yes/No (Extracurricular_Activities,
          Internet_Access_at_Home). Genera 0/1 sin falsa jerarquía.
        - Ordinal Encoding: Family_Income_Level (Low=0, Medium=1, High=2).
          Preserva la jerarquía inherente de la variable.
        - One-Hot Encoding: Gender, Department, Parent_Education_Level.
          Variables nominales sin orden → evita jerarquías artificiales.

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


# ─── PASO 6: CREAR TARGETS ───────────────────────────────────────────────────

def create_classification_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea la variable objetivo binaria para clasificación.

    Criterio: target=1 si Grade ∈ {A, B} (alto rendimiento),
              target=0 si Grade ∈ {C, D, F} (bajo rendimiento).

    Args:
        df: DataFrame con columna Grade.

    Returns:
        DataFrame con columna 'target' añadida.
    """
    df = df.copy()
    df["target"] = df["Grade"].apply(lambda x: 1 if x in ["A", "B"] else 0)
    return df


def create_regression_target(df: pd.DataFrame, total_score_raw: pd.Series) -> pd.DataFrame:
    """
    Restaura Total_Score en escala original como target de regresión.

    Dado que Total_Score fue escalado, esta función añade la versión
    original sin escalar como columna 'total_score_raw' para regresión.

    Args:
        df: DataFrame preprocesado (con Total_Score escalado).
        total_score_raw: Serie con los valores originales de Total_Score.

    Returns:
        DataFrame con columna 'total_score_raw' añadida.
    """
    df = df.copy()
    df["total_score_raw"] = total_score_raw.values
    return df


# ─── PIPELINE COMPLETO ───────────────────────────────────────────────────────

def full_pipeline(filepath: str) -> dict:
    """
    Ejecuta el pipeline completo de preprocesamiento.

    Orden: carga → limpieza → ingeniería de features → escalado →
           imputación → codificación → creación de targets.

    Args:
        filepath: Ruta al CSV con datos crudos.

    Returns:
        Diccionario con:
            'df': DataFrame completo preprocesado con ambos targets.
            'X': Features (sin targets ni Grade).
            'y_clf': Variable objetivo para clasificación (binaria).
            'y_reg': Variable objetivo para regresión (Total_Score original).
    """
    df = load_raw_data(filepath)
    df = drop_id_columns(df)
    df = remove_duplicates(df)

    total_score_raw = df["Total_Score"].copy()
    grade_col = df["Grade"].copy()

    df = extract_features(df)
    df = scale_numerical(df)
    df = impute_categorical(df)
    df = encode_categorical(df)
    df = create_classification_target(df)
    df = create_regression_target(df, total_score_raw)

    df = df.drop(columns=["Grade"])

    X = df.drop(columns=["target", "total_score_raw"])
    y_clf = df["target"]
    y_reg = df["total_score_raw"]

    return {"df": df, "X": X, "y_clf": y_clf, "y_reg": y_reg}


def split_data(X, y, test_size: float = 0.2, stratify=None):
    """
    Divide features y target en conjuntos de entrenamiento y prueba.

    Args:
        X: DataFrame o array de features.
        y: Serie o array del target.
        test_size: Proporción del conjunto de prueba (por defecto 0.2).
        stratify: Variable para estratificación (usar y_clf para clasificación).

    Returns:
        Tupla (X_train, X_test, y_train, y_test).
    """
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )
