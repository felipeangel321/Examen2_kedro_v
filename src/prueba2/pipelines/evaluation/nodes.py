"""
Pipeline de evaluación mediante validación cruzada.

Aplica StratifiedKFold (k=5) para clasificadores y KFold (k=5) para regresores.
Calcula múltiples métricas por fold para comparación rigurosa entre modelos.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)


def _build_classifiers(params: dict, rs: int) -> dict:
    lrc = params.get("clf_logistic_regression", {})
    dtc = params.get("clf_decision_tree", {})
    rfc = params.get("clf_random_forest", {})
    knc = params.get("clf_knn", {})
    svc = params.get("clf_svc", {})
    return {
        "LogisticRegression": Pipeline([("clf", LogisticRegression(
            C=lrc.get("C", 1.0),
            max_iter=lrc.get("max_iter", 1000),
            solver=lrc.get("solver", "lbfgs"),
            random_state=rs,
        ))]),
        "DecisionTree": Pipeline([("clf", DecisionTreeClassifier(
            max_depth=dtc.get("max_depth", 10),
            min_samples_split=dtc.get("min_samples_split", 5),
            criterion=dtc.get("criterion", "gini"),
            random_state=rs,
        ))]),
        "RandomForest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=rfc.get("n_estimators", 200),
            max_depth=rfc.get("max_depth", 15),
            random_state=rs, n_jobs=-1,
        ))]),
        "GaussianNB": Pipeline([("clf", GaussianNB())]),
        "KNN": Pipeline([("clf", KNeighborsClassifier(
            n_neighbors=knc.get("n_neighbors", 5),
        ))]),
        "SVC": Pipeline([("clf", SVC(
            kernel=svc.get("kernel", "rbf"),
            C=svc.get("C", 1.0),
            probability=True, random_state=rs,
        ))]),
    }


def _build_regressors(params: dict, rs: int) -> dict:
    dtc = params.get("reg_decision_tree", {})
    rfc = params.get("reg_random_forest", {})
    knc = params.get("reg_knn", {})
    svc = params.get("reg_svr", {})
    return {
        "LinearRegression": Pipeline([("reg", LinearRegression())]),
        "PolynomialRegression": Pipeline([
            ("poly", PolynomialFeatures(
                degree=params.get("reg_polynomial_degree", 2),
                include_bias=True,
            )),
            ("reg", LinearRegression()),
        ]),
        "DecisionTree": Pipeline([("reg", DecisionTreeRegressor(
            max_depth=dtc.get("max_depth", 10),
            min_samples_split=dtc.get("min_samples_split", 5),
            random_state=rs,
        ))]),
        "RandomForest": Pipeline([("reg", RandomForestRegressor(
            n_estimators=rfc.get("n_estimators", 200),
            max_depth=rfc.get("max_depth", 15),
            random_state=rs, n_jobs=-1,
        ))]),
        "KNN": Pipeline([("reg", KNeighborsRegressor(
            n_neighbors=knc.get("n_neighbors", 5),
        ))]),
        "SVR": Pipeline([("reg", SVR(
            kernel=svc.get("kernel", "rbf"),
            C=svc.get("C", 1.0),
        ))]),
    }


def cross_validate_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Validación cruzada estratificada para 6 clasificadores.

    Estrategia: StratifiedKFold k=5, shuffle=True.
    Justificación: clase positiva minoritaria (13.1%) → estratificación garantiza
    representación uniforme del desbalance en cada fold.
    Métricas calculadas: F1, Accuracy, Precision, Recall, ROC-AUC.

    Args:
        X_train: Features de entrenamiento.
        y_train: Etiquetas (DataFrame 1 columna).
        params: Diccionario params:modeling con random_state y cv_folds.

    Returns:
        DataFrame con media y desviación estándar de cada métrica por modelo.
    """
    y_tr = y_train.squeeze()
    rs = params.get("random_state", 42)
    cv_folds = params.get("cv_folds", 5)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)

    scoring = {
        "accuracy": "accuracy",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": "precision",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }

    classifiers = _build_classifiers(params, rs)
    rows = []

    for name, pipeline in classifiers.items():
        scores = cross_validate(
            pipeline, X_train, y_tr,
            cv=skf, scoring=scoring, n_jobs=-1,
        )
        rows.append({
            "Modelo": name,
            "F1_mean": round(float(scores["test_f1"].mean()), 4),
            "F1_std": round(float(scores["test_f1"].std()), 4),
            "Accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "Precision_mean": round(float(scores["test_precision"].mean()), 4),
            "Recall_mean": round(float(scores["test_recall"].mean()), 4),
            "ROC_AUC_mean": round(float(scores["test_roc_auc"].mean()), 4),
        })
        logger.info(
            "CV %s: F1=%.4f±%.4f  AUC=%.4f",
            name, rows[-1]["F1_mean"], rows[-1]["F1_std"], rows[-1]["ROC_AUC_mean"],
        )

    return pd.DataFrame(rows)


def cross_validate_regressors(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Validación cruzada para 6 modelos de regresión.

    Estrategia: KFold k=5, shuffle=True.
    Justificación: target continuo (Total_Score) sin necesidad de estratificación;
    KFold asegura que cada fold tenga una muestra representativa del rango de valores.
    Métricas calculadas: R², MAE, RMSE.

    Args:
        X_train: Features de entrenamiento (sin Total_Score).
        y_train: Target continuo Total_Score en escala original.
        params: Diccionario params:modeling con random_state y cv_folds.

    Returns:
        DataFrame con media y desviación estándar de R², MAE y RMSE por modelo.
    """
    y_tr = y_train.squeeze()
    rs = params.get("random_state", 42)
    cv_folds = params.get("cv_folds", 5)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=rs)

    scoring = {
        "r2": "r2",
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
    }

    regressors = _build_regressors(params, rs)
    rows = []

    for name, pipeline in regressors.items():
        scores = cross_validate(
            pipeline, X_train, y_tr,
            cv=kf, scoring=scoring, n_jobs=-1,
        )
        rows.append({
            "Modelo": name,
            "R2_mean": round(float(scores["test_r2"].mean()), 4),
            "R2_std": round(float(scores["test_r2"].std()), 4),
            "MAE_mean": round(float(-scores["test_neg_mae"].mean()), 4),
            "RMSE_mean": round(float(-scores["test_neg_rmse"].mean()), 4),
        })
        logger.info(
            "CV %s: R²=%.4f±%.4f  RMSE=%.4f",
            name, rows[-1]["R2_mean"], rows[-1]["R2_std"], rows[-1]["RMSE_mean"],
        )

    return pd.DataFrame(rows)
