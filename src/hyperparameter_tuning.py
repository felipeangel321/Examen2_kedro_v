"""
Optimización de hiperparámetros con GridSearchCV y RandomizedSearchCV.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

RANDOM_STATE = 42
CV_FOLDS = 5
MODELS_DIR = Path(__file__).parent.parent / "models" / "trained_models"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def get_grid_search_configs() -> dict:
    """
    Retorna configuraciones de grilla para GridSearchCV.

    Se usa GridSearch para modelos con espacio de búsqueda pequeño y bien definido
    (Logistic Regression y Decision Tree), donde la búsqueda exhaustiva es viable.

    Returns:
        Diccionario {nombre_modelo: {estimator, param_grid}}.
    """
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(random_state=RANDOM_STATE),
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "solver": ["lbfgs", "liblinear"],
                "max_iter": [500, 1000],
            },
        },
        "decision_tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"],
            },
        },
    }


def get_random_search_configs() -> dict:
    """
    Retorna configuraciones de distribución para RandomizedSearchCV.

    Se usa RandomizedSearch para modelos con espacio de búsqueda grande
    (Random Forest y Gradient Boosting), donde la búsqueda exhaustiva
    sería computacionalmente prohibitiva.

    Returns:
        Diccionario {nombre_modelo: {estimator, param_dist}}.
    """
    return {
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_dist": {
                "n_estimators": [50, 100, 200, 300, 500],
                "max_depth": [5, 10, 15, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2"],
            },
        },
        "gradient_boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_dist": {
                "n_estimators": [50, 100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "min_samples_split": [2, 5, 10],
            },
        },
    }


def run_grid_search(
    estimator, param_grid: dict, X_train, y_train,
    scoring: str = "f1", cv: int = CV_FOLDS
) -> GridSearchCV:
    """
    Ejecuta GridSearchCV y retorna el objeto ajustado con el mejor estimador.

    Args:
        estimator: Estimador sklearn base (sin entrenar).
        param_grid: Diccionario de parámetros a explorar exhaustivamente.
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento.
        scoring: Métrica a optimizar (por defecto 'f1').
        cv: Número de folds para validación cruzada (por defecto 5).

    Returns:
        GridSearchCV ajustado con best_estimator_ disponible.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=skf,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    gs.fit(X_train, y_train)
    return gs


def run_randomized_search(
    estimator, param_dist: dict, X_train, y_train,
    n_iter: int = 40, scoring: str = "f1", cv: int = CV_FOLDS
) -> RandomizedSearchCV:
    """
    Ejecuta RandomizedSearchCV y retorna el objeto ajustado con el mejor estimador.

    Args:
        estimator: Estimador sklearn base (sin entrenar).
        param_dist: Diccionario de distribuciones/listas de parámetros a muestrear.
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento.
        n_iter: Número de combinaciones a evaluar (por defecto 40).
        scoring: Métrica a optimizar (por defecto 'f1').
        cv: Número de folds para validación cruzada (por defecto 5).

    Returns:
        RandomizedSearchCV ajustado con best_estimator_ disponible.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rs = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=skf,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
    )
    rs.fit(X_train, y_train)
    return rs


def summarize_search(searcher, model_name: str, baseline_score: float = None) -> dict:
    """
    Extrae el resumen de resultados de un searcher ajustado.

    Args:
        searcher: GridSearchCV o RandomizedSearchCV ya ajustado.
        model_name: Nombre del modelo para el reporte.
        baseline_score: Score del modelo sin optimizar para calcular la mejora.

    Returns:
        Diccionario con tipo de búsqueda, mejores parámetros, score CV
        y mejora respecto al baseline (si se proporcionó).
    """
    summary = {
        "model": model_name,
        "search_type": type(searcher).__name__,
        "best_cv_score": round(searcher.best_score_, 4),
        "best_params": searcher.best_params_,
    }
    if baseline_score is not None:
        summary["baseline_score"] = round(baseline_score, 4)
        summary["improvement"] = round(searcher.best_score_ - baseline_score, 4)
    return summary


def plot_top_params(searcher, param_name: str, model_name: str = "", save_path: str = None):
    """
    Grafica el impacto de un hiperparámetro sobre el F1 Score en validación cruzada.

    Args:
        searcher: GridSearchCV o RandomizedSearchCV ajustado.
        param_name: Nombre del hiperparámetro a visualizar.
        model_name: Nombre del modelo para el título del gráfico.
        save_path: Ruta para guardar la imagen. Si es None, no guarda.
    """
    results = pd.DataFrame(searcher.cv_results_)
    col = f"param_{param_name}"
    if col not in results.columns:
        print(f"Parámetro '{param_name}' no encontrado.")
        return

    agg = (
        results[[col, "mean_test_score", "std_test_score"]]
        .dropna()
        .sort_values(col)
    )
    x = agg[col].astype(str)
    y = agg["mean_test_score"]
    err = agg["std_test_score"]

    plt.figure(figsize=(9, 5))
    plt.errorbar(range(len(x)), y, yerr=err, marker="o", capsize=4)
    plt.xticks(range(len(x)), x, rotation=30)
    plt.xlabel(param_name)
    plt.ylabel("F1 Score (CV Media)")
    plt.title(f"Impacto de '{param_name}' — {model_name}", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def save_tuned_model(searcher, name: str) -> str:
    """
    Guarda el mejor estimador del searcher en models/trained_models/.

    El archivo se guarda como {name}_tuned.joblib para distinguirlo
    del modelo baseline.

    Args:
        searcher: GridSearchCV o RandomizedSearchCV ajustado.
        name: Nombre base del modelo (sin sufijo ni extensión).

    Returns:
        Ruta absoluta del archivo guardado como string.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}_tuned.joblib"
    joblib.dump(searcher.best_estimator_, path)
    print(f"Modelo optimizado guardado: {path}")
    return str(path)
