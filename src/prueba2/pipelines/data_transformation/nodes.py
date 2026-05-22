import logging
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    # Las tres features se crean ANTES del escalado para que también sean
    # estandarizadas junto con el resto de variables numéricas.
    # score_gap captura la evolución del estudiante entre parcial y final.
    # study_efficiency relaciona rendimiento total con horas de estudio (+1 evita división por 0).
    # is_high_stress binariza el nivel de estrés en el umbral clínico >7.
    df = df.copy()
    df['score_gap'] = df['Final_Score'] - df['Midterm_Score']
    df['study_efficiency'] = df['Total_Score'] / (df['Study_Hours_per_Week'] + 1)
    df['is_high_stress'] = (df['Stress_Level (1-10)'] > 7).astype(int)
    logger.info("Features extraídas: score_gap, study_efficiency, is_high_stress")
    return df


def save_raw_total_score(df: pd.DataFrame) -> pd.DataFrame:
    # Total_Score debe guardarse ANTES de escalar porque es el target de regresión.
    # Una vez escalado pierde su rango original (0-100) y las métricas MAE/RMSE
    # dejarían de ser interpretables en unidades reales del puntaje.
    return df[['Total_Score']].copy()


def scale_numerical(df: pd.DataFrame, numerical_cols: list, scaler_type: str = "standard") -> pd.DataFrame:
    # El EDA (NB01) mostró que todas las variables numéricas tienen |sesgo| < 1
    # y menos del 5% de outliers por IQR — condiciones que justifican StandardScaler.
    # RobustScaler quedaría disponible si un dataset futuro presentara outliers
    # significativos. El escalado se aplica ANTES de la imputación KNN para que
    # las distancias euclídeas sean comparables entre variables de distinto rango.
    scalers = {
        "standard": StandardScaler(),  # media=0, std=1 — para distribuciones normales
        "robust":   RobustScaler(),    # mediana+IQR — cuando hay outliers > 5%
        "minmax":   MinMaxScaler(),    # rango [0,1] — para redes neuronales
    }
    scaler = scalers.get(scaler_type, StandardScaler())
    existing = [c for c in numerical_cols if c in df.columns]
    df = df.copy()
    df[existing] = scaler.fit_transform(df[existing])
    logger.info("Escalado '%s' aplicado a: %s", scaler_type, existing)
    return df


def impute_numerical_knn(df: pd.DataFrame, numerical_cols: list) -> pd.DataFrame:
    # Assignments_Avg y Attendance (%) tienen nulos diagnosticados como MCAR/MAR.
    # KNN con k=5 se aplica DESPUÉS del escalado porque el algoritmo calcula
    # distancias euclídeas: si se aplicara antes, variables de mayor rango
    # (ej. Total_Score 0-100) dominarían sobre variables de menor rango
    # (ej. Stress_Level 1-10), sesgando qué vecinos se consideran "cercanos".
    existing = [c for c in numerical_cols if c in df.columns]
    cols_with_nulls = [c for c in existing if df[c].isnull().any()]
    if not cols_with_nulls:
        logger.info("Sin valores faltantes en columnas numéricas — imputación omitida.")
        return df
    df = df.copy()
    imputer = KNNImputer(n_neighbors=5)
    df[existing] = imputer.fit_transform(df[existing])
    logger.info("KNN imputation aplicada (k=5) en columnas con nulos: %s", cols_with_nulls)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Binarias (Yes/No): LabelEncoder → 0/1. No se usa OHE porque solo hay
    # dos categorías y no existe riesgo de trampa de variable dummy.
    binary_cols = ['Extracurricular_Activities', 'Internet_Access_at_Home']
    le = LabelEncoder()
    for col in binary_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])

    # Ordinal: Family_Income_Level tiene jerarquía natural (Low < Medium < High),
    # por lo que el encoding ordinal preserva esa relación de orden. OHE la perdería.
    income_map = {'Low': 0, 'Medium': 1, 'High': 2}
    if 'Family_Income_Level' in df.columns:
        df['Family_Income_Level'] = df['Family_Income_Level'].map(income_map)

    # Nominales sin jerarquía: OHE con drop_first=False para que los modelos
    # basados en árboles (DecisionTree, RandomForest) puedan ver todas las
    # categorías. Los modelos lineales con regularización L2 manejan la
    # multicolinealidad, por lo que no es necesario drop_first.
    ohe_cols = ['Gender', 'Department', 'Parent_Education_Level']
    existing = [c for c in ohe_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing, drop_first=False)

    # sklearn no acepta columnas bool — se convierten a int (0/1).
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    logger.info("Encoding categórico aplicado")
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    # Definición del problema: clasificación binaria de alto rendimiento.
    # A y B representan dominio del curso (nota >= aprobación con distinción).
    # C, D y F representan rendimiento insuficiente o reprobación.
    # La tasa positiva resultante es ~13% — dataset desbalanceado, lo que
    # justifica usar F1 (no Accuracy) como métrica principal en los pipelines
    # de modeling y evaluation.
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
    # Un único split estratificado sirve para ambas tareas (clf y reg).
    # Estratificado por target de clasificación porque la tasa positiva es ~13%:
    # sin estratificación algunos folds podrían tener muy pocos positivos,
    # produciendo métricas inestables y splits no representativos.
    test_size    = params.get("test_size", 0.2)
    random_state = params.get("random_state", 42)

    y_clf = df_transformed["target"]

    # Total_Score y study_efficiency se excluyen de X_clf porque son derivadas
    # directas del target de regresión — incluirlas causaría data leakage
    # al entrenar clasificadores que indirectamente "verían" la nota final.
    clf_leak_cols = ["Total_Score", "study_efficiency"]
    X = df_transformed.drop(columns=["target"] + clf_leak_cols, errors="ignore")
    y_reg = raw_total_score["Total_Score"].values

    X_train, X_test, y_train_clf, y_test_clf = train_test_split(
        X, y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf,
    )

    # y_reg se alinea por índice con el split de clf para garantizar que
    # cada fila en X_train_reg corresponde exactamente al mismo estudiante
    # en y_train_reg (mismo split, mismo random_state).
    y_reg_series = pd.Series(y_reg, index=X.index, name="total_score_raw")
    y_train_reg  = y_reg_series.loc[y_train_clf.index]
    y_test_reg   = y_reg_series.loc[y_test_clf.index]

    # Para regresión se excluyen además Final_Score (es el target), score_gap
    # (= Final_Score - Midterm_Score, contiene el target) y study_efficiency
    # (= Total_Score / horas, contiene Total_Score). Se conservan Midterm,
    # Assignments, Quizzes, Projects y Participation como predictores disponibles
    # antes de conocer la nota final del curso.
    reg_leak_cols = ["Total_Score", "Final_Score", "score_gap", "study_efficiency"]
    X_train_reg = X_train.drop(columns=reg_leak_cols, errors="ignore")
    X_test_reg  = X_test.drop(columns=reg_leak_cols, errors="ignore")

    logger.info(
        "Split: train=%d, test=%d | clf pos_rate train=%.3f test=%.3f",
        len(X_train), len(X_test),
        y_train_clf.mean(), y_test_clf.mean(),
    )

    return (
        X_train, X_test,
        y_train_clf.to_frame(), y_test_clf.to_frame(),
        X_train_reg, X_test_reg,
        y_train_reg.to_frame(), y_test_reg.to_frame(),
    )
