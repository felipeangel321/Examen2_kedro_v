import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['score_gap'] = df['Final_Score'] - df['Midterm_Score']
    df['study_efficiency'] = df['Total_Score'] / (df['Study_Hours_per_Week'] + 1)
    df['is_high_stress'] = (df['Stress_Level (1-10)'] > 7).astype(int)
    logger.info("Features extraídas: score_gap, study_efficiency, is_high_stress")
    return df


def save_raw_total_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Guarda Total_Score en escala original antes del escalado.

    Necesario para usar Total_Score como target de regresión, ya que
    scale_numerical lo estandariza. Esta copia se alinea con df_transformed
    por índice en el nodo split_data_node.
    """
    return df[['Total_Score']].copy()


def scale_numerical(df: pd.DataFrame, numerical_cols: list) -> pd.DataFrame:
    existing = [c for c in numerical_cols if c in df.columns]
    scaler = StandardScaler()
    df = df.copy()
    df[existing] = scaler.fit_transform(df[existing])
    logger.info("Columnas escaladas: %s", existing)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    binary_cols = ['Extracurricular_Activities', 'Internet_Access_at_Home']
    le = LabelEncoder()
    for col in binary_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])

    income_map = {'Low': 0, 'Medium': 1, 'High': 2}
    if 'Family_Income_Level' in df.columns:
        df['Family_Income_Level'] = df['Family_Income_Level'].map(income_map)

    ohe_cols = ['Gender', 'Department', 'Parent_Education_Level']
    existing = [c for c in ohe_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing, drop_first=False)

    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    logger.info("Encoding categórico aplicado")
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['target'] = df['Grade'].apply(lambda x: 1 if x in ['A', 'B'] else 0)
    df = df.drop(columns=['Grade'])
    logger.info("Target creado — distribución:\n%s", df['target'].value_counts().to_string())
    return df


def split_data_node(
    df_transformed: pd.DataFrame,
    raw_total_score: pd.DataFrame,
    params: dict,
) -> tuple:
    """
    Divide los datos en conjuntos de entrenamiento y prueba para clasificación y regresión.

    Estrategia de split:
      - UN SOLO split estratificado por y_clf (target binario).
        Justificación: clase positiva minoritaria (13.1%) → la estratificación
        garantiza la misma proporción en train y test.
      - y_reg se alinea por índice a y_clf para evitar desalineación entre targets.
      - X_reg excluye Total_Score (es el target de regresión y causaría data leakage).

    Args:
        df_transformed: DataFrame preprocesado con columna 'target'.
        raw_total_score: DataFrame con Total_Score en escala original (sin escalar).
        params: Diccionario params:modeling con test_size y random_state.

    Returns:
        Tupla (X_train, X_test, y_train_clf, y_test_clf,
               X_train_reg, X_test_reg, y_train_reg, y_test_reg).
    """
    test_size = params.get("test_size", 0.2)
    random_state = params.get("random_state", 42)

    y_clf = df_transformed["target"]
    X = df_transformed.drop(columns=["target"])
    y_reg = raw_total_score["Total_Score"].values  # alinear por posición

    X_train, X_test, y_train_clf, y_test_clf = train_test_split(
        X, y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf,
    )

    y_reg_series = pd.Series(y_reg, index=X.index, name="total_score_raw")
    y_train_reg = y_reg_series.loc[y_train_clf.index]
    y_test_reg = y_reg_series.loc[y_test_clf.index]

    X_train_reg = X_train.drop(columns=["Total_Score"], errors="ignore")
    X_test_reg = X_test.drop(columns=["Total_Score"], errors="ignore")

    logger.info(
        "Split: train=%d, test=%d | clf pos_rate train=%.3f test=%.3f",
        len(X_train), len(X_test),
        y_train_clf.mean(), y_test_clf.mean(),
    )

    return (
        X_train,
        X_test,
        y_train_clf.to_frame(),
        y_test_clf.to_frame(),
        X_train_reg,
        X_test_reg,
        y_train_reg.to_frame(),
        y_test_reg.to_frame(),
    )
