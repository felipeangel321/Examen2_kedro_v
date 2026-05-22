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
    # GridSearchCV prueba TODAS las combinaciones del espacio definido (fuerza bruta).
    # Se aplica solo a LogisticRegression y DecisionTree porque sus espacios son
    # pequeños (<30 combinaciones), haciendo la búsqueda exhaustiva computacionalmente
    # viable. Para espacios grandes (RandomForest, GradientBoosting) se usa
    # RandomizedSearchCV en run_random_search.
    # Métrica de optimización: F1, no Accuracy, por el desbalance de clases (~13%).
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = y_train.squeeze()
    rs   = params.get("random_state", 42)
    cv   = params.get("cv_folds", 5)
    # StratifiedKFold dentro del search para mantener la proporción de positivos
    # en cada fold interno — misma razón que en el pipeline de evaluation.
    skf  = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rs)

    configs = {
        "LogisticRegression": {
            "pipeline": Pipeline([("clf", LogisticRegression(random_state=rs, max_iter=2000))]),
            # C controla la fuerza de regularización L2 (inverso: C pequeño = más regularización).
            # Se exploran 5 órdenes de magnitud para cubrir desde muy regularizado hasta casi libre.
            # liblinear se agrega como solver alternativo para datasets pequeños y penalización L1/L2.
            "param_grid": {
                "clf__C":        [0.01, 0.1, 1.0, 10.0, 100.0],
                "clf__solver":   ["lbfgs", "liblinear"],
                "clf__max_iter": [500, 1000],
            },
        },
        "DecisionTree": {
            "pipeline": Pipeline([("clf", DecisionTreeClassifier(random_state=rs))]),
            # max_depth controla el overfitting: sin límite el árbol memoriza el training set.
            # None se incluye como opción para comparar árbol irrestricto vs. podado.
            "param_grid": {
                "clf__max_depth":        [5, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__criterion":        ["gini", "entropy"],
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
            refit=True,   # re-entrena el mejor modelo con todo el training set
            verbose=0,
        )
        gs.fit(X_train, y_tr)
        rows.append({
            "Modelo":          name,
            "Tipo_Busqueda":   "GridSearchCV",
            "Mejor_Score_CV":  round(gs.best_score_, 4),
            "Mejores_Params":  str(gs.best_params_),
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
    # RandomizedSearchCV muestrea aleatoriamente n_iter=40 combinaciones del espacio.
    # Se aplica a RandomForest y GradientBoosting porque tienen espacios > 1000
    # combinaciones — GridSearch sería prohibitivo en tiempo de cómputo.
    # Con 40 iteraciones se cubre eficientemente el espacio y se converge a buenos
    # hiperparámetros sin garantizar el óptimo global.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr   = y_train.squeeze()
    rs     = params.get("random_state", 42)
    cv     = params.get("cv_folds", 5)
    n_iter = params.get("rs_n_iter", 40)
    skf    = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rs)

    configs = {
        "RandomForest": {
            "pipeline": Pipeline([("clf", RandomForestClassifier(random_state=rs, n_jobs=-1))]),
            "param_dist": {
                "clf__n_estimators":      [50, 100, 200, 300, 500],
                "clf__max_depth":         [5, 10, 15, 20, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf":  [1, 2, 4],
                # sqrt y log2 son las opciones estándar para clasificación;
                # reducen la correlación entre árboles del ensemble.
                "clf__max_features":      ["sqrt", "log2"],
            },
        },
        # GradientBoosting se agrega como alternativa a RandomForest porque
        # entrena los árboles secuencialmente (corrigiendo errores anteriores)
        # en lugar de en paralelo, lo que puede capturar patrones más complejos.
        "GradientBoosting": {
            "pipeline": Pipeline([("clf", GradientBoostingClassifier(random_state=rs))]),
            "param_dist": {
                "clf__n_estimators":      [50, 100, 200, 300],
                "clf__learning_rate":     [0.01, 0.05, 0.1, 0.2],
                "clf__max_depth":         [3, 5, 7],
                # subsample < 1 introduce estocasticidad (Stochastic GB), reduciendo
                # el overfitting al entrenar cada árbol sobre una submuestra aleatoria.
                "clf__subsample":         [0.7, 0.8, 0.9, 1.0],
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
            "Modelo":         name,
            "Tipo_Busqueda":  "RandomizedSearchCV",
            "Mejor_Score_CV": round(rs_search.best_score_, 4),
            "Mejores_Params": str(rs_search.best_params_),
        })
        path = MODELS_DIR / f"{name.lower()}_rs_tuned.joblib"
        joblib.dump(rs_search.best_estimator_, path)
        logger.info("RandomSearch %s → CV F1=%.4f → %s", name, rs_search.best_score_, path)

    return pd.DataFrame(rows)
