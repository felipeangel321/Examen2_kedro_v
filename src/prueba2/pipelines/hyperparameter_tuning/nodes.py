"""
Pipeline de optimización de hiperparámetros.

GridSearchCV (búsqueda exhaustiva) para modelos con espacio reducido:
  - LogisticRegression: C × solver × max_iter  →  20 combinaciones
  - DecisionTree:       max_depth × min_samples_split × criterion  →  24 combinaciones

RandomizedSearchCV (muestreo aleatorio) para espacios grandes:
  - RandomForest:       5 parámetros, 5+ valores c/u  →  40 iteraciones
  - GradientBoosting:   5 parámetros, 4+ valores c/u  →  40 iteraciones

Todos los estimadores se envuelven en sklearn Pipeline antes de la búsqueda.
Los mejores estimadores se serializan en models/trained_models/.
"""

import logging
import joblib
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).parents[4] / "models" / "trained_models"


def run_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    GridSearchCV exhaustivo para LogisticRegression y DecisionTree.

    Justificación: ambos tienen espacios de búsqueda pequeños y bien definidos
    (< 30 combinaciones cada uno), por lo que la búsqueda exhaustiva es viable
    computacionalmente y garantiza encontrar la combinación óptima.
    Métrica de optimización: F1 (apropiada para clases desbalanceadas).

    Args:
        X_train: Features de entrenamiento.
        y_train: Etiquetas de clasificación (DataFrame 1 columna).
        params: Diccionario params:modeling con random_state y cv_folds.

    Returns:
        DataFrame con modelo, tipo de búsqueda, mejor score CV y mejores parámetros.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = y_train.squeeze()
    rs = params.get("random_state", 42)
    cv = params.get("cv_folds", 5)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rs)

    configs = {
        "LogisticRegression": {
            "pipeline": Pipeline([("clf", LogisticRegression(random_state=rs, max_iter=2000))]),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "clf__solver": ["lbfgs", "liblinear"],
                "clf__max_iter": [500, 1000],
            },
        },
        "DecisionTree": {
            "pipeline": Pipeline([("clf", DecisionTreeClassifier(random_state=rs))]),
            "param_grid": {
                "clf__max_depth": [5, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__criterion": ["gini", "entropy"],
            },
        },
    }

    rows = []
    for name, cfg in configs.items():
        gs = GridSearchCV(
            cfg["pipeline"],
            cfg["param_grid"],
            scoring="f1",
            cv=skf,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        gs.fit(X_train, y_tr)
        rows.append({
            "Modelo": name,
            "Tipo_Busqueda": "GridSearchCV",
            "Mejor_Score_CV": round(gs.best_score_, 4),
            "Mejores_Params": str(gs.best_params_),
        })
        path = MODELS_DIR / f"{name.lower()}_gs_tuned.joblib"
        joblib.dump(gs.best_estimator_, path)
        logger.info("GridSearch %s → CV F1=%.4f → %s", name, gs.best_score_, path)

    return pd.DataFrame(rows)


def run_random_search(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    RandomizedSearchCV para RandomForest y GradientBoosting.

    Justificación: ambos tienen espacios de búsqueda grandes (>1000 combinaciones),
    donde GridSearch sería computacionalmente prohibitivo. RandomizedSearch con
    n_iter=40 muestrea el espacio eficientemente y converge a buenos hiperparámetros
    con una fracción del costo computacional.
    Métrica de optimización: F1.

    Args:
        X_train: Features de entrenamiento.
        y_train: Etiquetas de clasificación (DataFrame 1 columna).
        params: Diccionario params:modeling con random_state, cv_folds, rs_n_iter.

    Returns:
        DataFrame con modelo, tipo de búsqueda, mejor score CV y mejores parámetros.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = y_train.squeeze()
    rs = params.get("random_state", 42)
    cv = params.get("cv_folds", 5)
    n_iter = params.get("rs_n_iter", 40)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rs)

    configs = {
        "RandomForest": {
            "pipeline": Pipeline([("clf", RandomForestClassifier(random_state=rs, n_jobs=-1))]),
            "param_dist": {
                "clf__n_estimators": [50, 100, 200, 300, 500],
                "clf__max_depth": [5, 10, 15, 20, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2"],
            },
        },
        "GradientBoosting": {
            "pipeline": Pipeline([("clf", GradientBoostingClassifier(random_state=rs))]),
            "param_dist": {
                "clf__n_estimators": [50, 100, 200, 300],
                "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
                "clf__max_depth": [3, 5, 7],
                "clf__subsample": [0.7, 0.8, 0.9, 1.0],
                "clf__min_samples_split": [2, 5, 10],
            },
        },
    }

    rows = []
    for name, cfg in configs.items():
        rs_search = RandomizedSearchCV(
            cfg["pipeline"],
            cfg["param_dist"],
            n_iter=n_iter,
            scoring="f1",
            cv=skf,
            n_jobs=-1,
            random_state=rs,
            refit=True,
            verbose=0,
        )
        rs_search.fit(X_train, y_tr)
        rows.append({
            "Modelo": name,
            "Tipo_Busqueda": "RandomizedSearchCV",
            "Mejor_Score_CV": round(rs_search.best_score_, 4),
            "Mejores_Params": str(rs_search.best_params_),
        })
        path = MODELS_DIR / f"{name.lower()}_rs_tuned.joblib"
        joblib.dump(rs_search.best_estimator_, path)
        logger.info("RandomSearch %s → CV F1=%.4f → %s", name, rs_search.best_score_, path)

    return pd.DataFrame(rows)
