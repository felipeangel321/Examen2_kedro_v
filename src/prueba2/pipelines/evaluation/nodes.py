import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)


def _build_classifiers(params: dict, rs: int) -> dict:
    dtc = params.get("clf_decision_tree", {})
    gnb = params.get("clf_gaussian_nb", {})
    knc = params.get("clf_knn", {})
    lrc = params.get("clf_logistic_regression", {})
    rfc = params.get("clf_random_forest", {})
    svc = params.get("clf_svc", {})
    return {
        "DecisionTree": Pipeline([("clf", DecisionTreeClassifier(
            criterion=dtc.get("criterion", "gini"),
            max_depth=dtc.get("max_depth"),
            min_samples_split=dtc.get("min_samples_split", 2),
            min_samples_leaf=dtc.get("min_samples_leaf", 1),
            class_weight=dtc.get("class_weight"),
            random_state=rs,
        ))]),
        "GaussianNB": Pipeline([("clf", GaussianNB(
            var_smoothing=gnb.get("var_smoothing", 1e-9),
        ))]),
        "KNN": Pipeline([("clf", KNeighborsClassifier(
            n_neighbors=knc.get("n_neighbors", 5),
            weights=knc.get("weights", "uniform"),
            algorithm=knc.get("algorithm", "auto"),
        ))]),
        "LogisticRegression": Pipeline([("clf", LogisticRegression(
            penalty=lrc.get("penalty", "l2"),
            C=lrc.get("C", 1.0),
            solver=lrc.get("solver", "lbfgs"),
            max_iter=lrc.get("max_iter", 1000),
            class_weight=lrc.get("class_weight"),
            random_state=rs,
        ))]),
        "RandomForest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=rfc.get("n_estimators", 100),
            max_features=rfc.get("max_features", "sqrt"),
            max_depth=rfc.get("max_depth"),
            class_weight=rfc.get("class_weight"),
            n_jobs=-1, random_state=rs,
        ))]),
        "SVC": Pipeline([("clf", SVC(
            C=svc.get("C", 1.0),
            kernel=svc.get("kernel", "rbf"),
            gamma=svc.get("gamma", "scale"),
            class_weight=svc.get("class_weight", "balanced"),
            probability=True, random_state=rs,
        ))]),
    }


def _build_regressors(params: dict, rs: int) -> dict:
    dtc     = params.get("reg_decision_tree", {})
    knc     = params.get("reg_knn", {})
    rfc     = params.get("reg_random_forest", {})
    svr     = params.get("reg_svr", {})
    poly_deg = params.get("reg_polynomial_degree", 2)
    return {
        "LinearRegression": Pipeline([("reg", LinearRegression())]),
        "PolynomialRegression": Pipeline([
            ("poly", PolynomialFeatures(degree=poly_deg, include_bias=True)),
            ("reg", LinearRegression()),
        ]),
        "DecisionTree": Pipeline([("reg", DecisionTreeRegressor(
            criterion=dtc.get("criterion", "squared_error"),
            max_depth=dtc.get("max_depth"),
            random_state=rs,
        ))]),
        "KNN": Pipeline([("reg", KNeighborsRegressor(
            n_neighbors=knc.get("n_neighbors", 5),
            weights=knc.get("weights", "uniform"),
        ))]),
        "RandomForest": Pipeline([("reg", RandomForestRegressor(
            n_estimators=rfc.get("n_estimators", 100),
            max_features=rfc.get("max_features", 1.0),
            max_depth=rfc.get("max_depth"),
            n_jobs=-1, random_state=rs,
        ))]),
        "SVR": Pipeline([("reg", SVR(
            kernel=svr.get("kernel", "rbf"),
            gamma=svr.get("gamma", "scale"),
            C=svr.get("C", 1.0),
            epsilon=svr.get("epsilon", 0.1),
        ))]),
    }


def cross_validate_classifiers(
    X_train: pd.DataFrame, y_train: pd.DataFrame, params: dict,
) -> pd.DataFrame:
    # StratifiedKFold garantiza que la proporción de positivos (~13%) se mantenga
    # en cada fold. Con KFold estándar algunos folds podrían tener muy pocos
    # positivos, produciendo métricas inestables o errores en ROC-AUC.
    # k=5 es el estándar para 5000 muestras: buen equilibrio entre sesgo
    # (k pequeño) y varianza (k grande) en la estimación del error.
    y_tr      = y_train.squeeze()
    rs        = params.get("random_state", 42)
    cv_folds  = params.get("cv_folds", 5)
    skf       = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    # make_scorer con zero_division=0 evita warnings cuando un fold no predice
    # ningún positivo — puede ocurrir con modelos conservadores y desbalance alto.
    scoring = {
        "accuracy":  "accuracy",
        "f1":        make_scorer(f1_score, zero_division=0),
        "precision": "precision",
        "recall":    "recall",
        "roc_auc":   "roc_auc",
    }
    rows = []
    for name, pipeline in _build_classifiers(params, rs).items():
        scores = cross_validate(pipeline, X_train, y_tr, cv=skf, scoring=scoring, n_jobs=-1)
        rows.append({
            "Modelo":         name,
            "F1_mean":        round(float(scores["test_f1"].mean()), 4),
            "F1_std":         round(float(scores["test_f1"].std()), 4),
            "Accuracy_mean":  round(float(scores["test_accuracy"].mean()), 4),
            "Precision_mean": round(float(scores["test_precision"].mean()), 4),
            "Recall_mean":    round(float(scores["test_recall"].mean()), 4),
            "ROC_AUC_mean":   round(float(scores["test_roc_auc"].mean()), 4),
        })
        logger.info("CV %s: F1=%.4f±%.4f  AUC=%.4f",
                    name, rows[-1]["F1_mean"], rows[-1]["F1_std"], rows[-1]["ROC_AUC_mean"])
    return pd.DataFrame(rows)


def cross_validate_regressors(
    X_train: pd.DataFrame, y_train: pd.DataFrame, params: dict,
) -> pd.DataFrame:
    # KFold estándar (sin estratificación) porque el target es continuo (Total_Score).
    # La estratificación aplica para targets categóricos; en regresión no hay
    # clases que balancear entre folds.
    y_tr     = y_train.squeeze()
    rs       = params.get("random_state", 42)
    cv_folds = params.get("cv_folds", 5)
    kf       = KFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    scoring  = {
        "r2":       "r2",
        "neg_mae":  "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
    }
    rows = []
    for name, pipeline in _build_regressors(params, rs).items():
        scores = cross_validate(pipeline, X_train, y_tr, cv=kf, scoring=scoring, n_jobs=-1)
        rows.append({
            "Modelo":    name,
            "R2_mean":   round(float(scores["test_r2"].mean()), 4),
            "R2_std":    round(float(scores["test_r2"].std()), 4),
            "MAE_mean":  round(float(-scores["test_neg_mae"].mean()), 4),
            "RMSE_mean": round(float(-scores["test_neg_rmse"].mean()), 4),
        })
        logger.info("CV %s: R²=%.4f±%.4f  MAE=%.4f",
                    name, rows[-1]["R2_mean"], rows[-1]["R2_std"], rows[-1]["MAE_mean"])
    return pd.DataFrame(rows)
