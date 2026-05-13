"""
Pipeline de modelado supervisado.

Entrena 6 clasificadores y 6 regresores usando sklearn Pipeline.
Cada modelo queda envuelto en un Pipeline para garantizar reproducibilidad
y facilitar la integración con otras etapas del flujo.
"""

import logging
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).parents[4] / "models" / "trained_models"


def _build_classifiers(params: dict, rs: int) -> dict:
    lrc = params.get("clf_logistic_regression", {})
    dtc = params.get("clf_decision_tree", {})
    rfc = params.get("clf_random_forest", {})
    knc = params.get("clf_knn", {})
    svc = params.get("clf_svc", {})
    return {
        "LogisticRegression": Pipeline([
            ("clf", LogisticRegression(
                C=lrc.get("C", 1.0),
                max_iter=lrc.get("max_iter", 1000),
                solver=lrc.get("solver", "lbfgs"),
                random_state=rs,
            ))
        ]),
        "DecisionTree": Pipeline([
            ("clf", DecisionTreeClassifier(
                max_depth=dtc.get("max_depth", 10),
                min_samples_split=dtc.get("min_samples_split", 5),
                criterion=dtc.get("criterion", "gini"),
                random_state=rs,
            ))
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=rfc.get("n_estimators", 200),
                max_depth=rfc.get("max_depth", 15),
                min_samples_split=rfc.get("min_samples_split", 5),
                random_state=rs,
                n_jobs=-1,
            ))
        ]),
        "GaussianNB": Pipeline([
            ("clf", GaussianNB())
        ]),
        "KNN": Pipeline([
            ("clf", KNeighborsClassifier(
                n_neighbors=knc.get("n_neighbors", 5),
            ))
        ]),
        "SVC": Pipeline([
            ("clf", SVC(
                kernel=svc.get("kernel", "rbf"),
                C=svc.get("C", 1.0),
                probability=True,
                random_state=rs,
            ))
        ]),
    }


def _build_regressors(params: dict, rs: int) -> dict:
    dtc = params.get("reg_decision_tree", {})
    rfc = params.get("reg_random_forest", {})
    knc = params.get("reg_knn", {})
    svc = params.get("reg_svr", {})
    return {
        "LinearRegression": Pipeline([
            ("reg", LinearRegression(fit_intercept=True))
        ]),
        "PolynomialRegression": Pipeline([
            ("poly", PolynomialFeatures(
                degree=params.get("reg_polynomial_degree", 2),
                include_bias=True,
                interaction_only=False,
            )),
            ("reg", LinearRegression(fit_intercept=True)),
        ]),
        "DecisionTree": Pipeline([
            ("reg", DecisionTreeRegressor(
                max_depth=dtc.get("max_depth", 10),
                min_samples_split=dtc.get("min_samples_split", 5),
                random_state=rs,
            ))
        ]),
        "RandomForest": Pipeline([
            ("reg", RandomForestRegressor(
                n_estimators=rfc.get("n_estimators", 200),
                max_depth=rfc.get("max_depth", 15),
                random_state=rs,
                n_jobs=-1,
            ))
        ]),
        "KNN": Pipeline([
            ("reg", KNeighborsRegressor(
                n_neighbors=knc.get("n_neighbors", 5),
            ))
        ]),
        "SVR": Pipeline([
            ("reg", SVR(
                kernel=svc.get("kernel", "rbf"),
                C=svc.get("C", 1.0),
            ))
        ]),
    }


def train_and_evaluate_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Entrena 6 clasificadores con sklearn Pipeline y evalúa en conjunto de prueba.

    Modelos: LogisticRegression, DecisionTree, RandomForest,
             GaussianNB, KNN, SVC.
    Métricas: Accuracy, F1, Precision, Recall, ROC-AUC.
    Cada Pipeline entrenado se serializa como .joblib en models/trained_models/.

    Args:
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento (DataFrame 1 columna).
        X_test: Features de prueba.
        y_test: Etiquetas de prueba (DataFrame 1 columna).
        params: Diccionario de hiperparámetros (params:modeling).

    Returns:
        DataFrame con métricas de prueba para cada modelo.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = y_train.squeeze()
    y_te = y_test.squeeze()
    rs = params.get("random_state", 42)

    classifiers = _build_classifiers(params, rs)
    rows = []

    for name, pipeline in classifiers.items():
        pipeline.fit(X_train, y_tr)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        rows.append({
            "Modelo": name,
            "Accuracy": round(accuracy_score(y_te, y_pred), 4),
            "F1": round(f1_score(y_te, y_pred, zero_division=0), 4),
            "Precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_te, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_te, y_prob), 4),
        })
        path = MODELS_DIR / f"{name.lower()}_kedro_clf.joblib"
        joblib.dump(pipeline, path)
        logger.info("Clasificador %s entrenado — F1=%.4f → %s", name, rows[-1]["F1"], path)

    return pd.DataFrame(rows)


def train_and_evaluate_regressors(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Entrena 6 regresores con sklearn Pipeline y evalúa en conjunto de prueba.

    Modelos: LinearRegression, PolynomialRegression (grado 2), DecisionTree,
             RandomForest, KNN, SVR.
    Métricas: R², MAE, RMSE.
    Cada Pipeline entrenado se serializa como .joblib en models/trained_models/.

    Args:
        X_train: Features de entrenamiento (sin Total_Score como columna).
        y_train: Target continuo Total_Score en escala original.
        X_test: Features de prueba.
        y_test: Target continuo de prueba.
        params: Diccionario de hiperparámetros (params:modeling).

    Returns:
        DataFrame con métricas de prueba para cada modelo.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = y_train.squeeze()
    y_te = y_test.squeeze()
    rs = params.get("random_state", 42)

    regressors = _build_regressors(params, rs)
    rows = []

    for name, pipeline in regressors.items():
        pipeline.fit(X_train, y_tr)
        y_pred = pipeline.predict(X_test)
        r2 = r2_score(y_te, y_pred)
        mae = mean_absolute_error(y_te, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        rows.append({
            "Modelo": name,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
        })
        path = MODELS_DIR / f"{name.lower()}_kedro_reg.joblib"
        joblib.dump(pipeline, path)
        logger.info("Regresor %s entrenado — R²=%.4f → %s", name, r2, path)

    return pd.DataFrame(rows)
