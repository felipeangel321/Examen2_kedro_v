import logging
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df['score_gap'] = df['Final_Score'] - df['Midterm_Score']
    df['study_efficiency'] = df['Total_Score'] / (df['Study_Hours_per_Week'] + 1)
    df['is_high_stress'] = (df['Stress_Level (1-10)'] > 7).astype(int)
    logger.info("Features extraídas: score_gap, study_efficiency, is_high_stress")
    return df

def scale_numerical(df: pd.DataFrame, numerical_cols: list) -> pd.DataFrame:
    existing = [c for c in numerical_cols if c in df.columns]
    scaler = StandardScaler()
    df[existing] = scaler.fit_transform(df[existing])
    logger.info(f"Columnas escaladas: {existing}")
    return df

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    # Label Encoding para binarias
    binary_cols = ['Extracurricular_Activities', 'Internet_Access_at_Home']
    le = LabelEncoder()
    for col in binary_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])

    # Label Encoding para Family_Income_Level (tiene orden)
    income_map = {'Low': 0, 'Medium': 1, 'High': 2}
    if 'Family_Income_Level' in df.columns:
        df['Family_Income_Level'] = df['Family_Income_Level'].map(income_map)

    # One-Hot para Gender, Department, Parent_Education_Level
    ohe_cols = ['Gender', 'Department', 'Parent_Education_Level']
    existing = [c for c in ohe_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing, drop_first=False)

    # Convertir booleanos a int
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    logger.info("Encoding categórico aplicado")
    return df

def create_target(df: pd.DataFrame) -> pd.DataFrame:
    df['target'] = df['Grade'].apply(lambda x: 1 if x in ['A', 'B'] else 0)
    df = df.drop(columns=['Grade'])
    logger.info(f"Target creado — distribución:\n{df['target'].value_counts()}")
    return df