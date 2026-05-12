"""
Evaluación, validación cruzada y comparación de modelos de clasificación.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay,
    classification_report,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
CV_FOLDS = 5
RANDOM_STATE = 42


def evaluate_single(model, X_test, y_test, model_name: str = "model") -> dict:
    """
    Calcula métricas de clasificación para un modelo en el conjunto de prueba.

    Métricas calculadas: accuracy, precision, recall, F1-score y ROC-AUC.

    Args:
        model: Estimador sklearn entrenado.
        X_test: Features del conjunto de prueba.
        y_test: Etiquetas reales del conjunto de prueba.
        model_name: Nombre identificador del modelo para el reporte.

    Returns:
        Diccionario con las métricas redondeadas a 4 decimales.
    """
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )
    return {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
    }


def cross_validate_model(model, X, y, cv: int = CV_FOLDS) -> dict:
    """
    Ejecuta validación cruzada estratificada y retorna media y desviación estándar.

    Usa StratifiedKFold para mantener la proporción de clases en cada fold.

    Args:
        model: Estimador sklearn (no necesariamente entrenado).
        X: Features completas del dataset.
        y: Etiquetas completas del dataset.
        cv: Número de folds (por defecto 5).

    Returns:
        Diccionario con {metrica_mean, metrica_std} para cada métrica.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    results = cross_validate(model, X, y, cv=skf, scoring=scoring)
    summary = {}
    for metric in scoring:
        scores = results[f"test_{metric}"]
        summary[f"{metric}_mean"] = round(scores.mean(), 4)
        summary[f"{metric}_std"] = round(scores.std(), 4)
    return summary


def evaluate_all_models(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Evalúa todos los modelos en el conjunto de prueba y retorna tabla comparativa.

    Args:
        trained_models: Diccionario {nombre: estimador_entrenado}.
        X_test: Features del conjunto de prueba.
        y_test: Etiquetas reales del conjunto de prueba.

    Returns:
        DataFrame con métricas por modelo, ordenado por F1-Score descendente.
    """
    rows = [
        evaluate_single(model, X_test, y_test, model_name=name)
        for name, model in trained_models.items()
    ]
    return (
        pd.DataFrame(rows)
        .set_index("model")
        .sort_values("f1_score", ascending=False)
    )


def cross_validate_all(models: dict, X, y, cv: int = CV_FOLDS) -> pd.DataFrame:
    """
    Aplica validación cruzada a todos los modelos y retorna tabla comparativa.

    Args:
        models: Diccionario {nombre: estimador_sklearn}.
        X: Features completas del dataset.
        y: Etiquetas completas del dataset.
        cv: Número de folds (por defecto 5).

    Returns:
        DataFrame con media y desviación estándar de cada métrica por modelo.
    """
    rows = []
    for name, model in models.items():
        row = cross_validate_model(model, X, y, cv=cv)
        row["model"] = name
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .set_index("model")
        .sort_values("f1_mean", ascending=False)
    )


def plot_metrics_comparison(metrics_df: pd.DataFrame, save_path: str = None):
    """
    Genera gráfico de barras comparando métricas entre todos los modelos.

    Args:
        metrics_df: DataFrame con métricas por modelo (índice = nombre del modelo).
        save_path: Ruta para guardar la imagen. Si es None, no guarda.
    """
    cols = [
        c for c in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        if c in metrics_df.columns
    ]
    ax = metrics_df[cols].plot(kind="bar", figsize=(14, 6), rot=30, colormap="tab10")
    ax.set_title("Comparación de Métricas por Modelo", fontsize=14)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "", save_path: str = None):
    """
    Genera y muestra la matriz de confusión de un modelo.

    Args:
        model: Estimador sklearn entrenado.
        X_test: Features del conjunto de prueba.
        y_test: Etiquetas reales del conjunto de prueba.
        model_name: Nombre del modelo para el título del gráfico.
        save_path: Ruta para guardar la imagen. Si es None, no guarda.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, ax=ax, cmap="Blues",
        display_labels=["Estándar (0)", "Alto (1)"]
    )
    ax.set_title(f"Matriz de Confusión — {model_name}", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_curves(trained_models: dict, X_test, y_test, save_path: str = None):
    """
    Grafica las curvas ROC de todos los modelos superpuestas.

    Solo incluye modelos que implementan predict_proba.

    Args:
        trained_models: Diccionario {nombre: estimador_entrenado}.
        X_test: Features del conjunto de prueba.
        y_test: Etiquetas reales del conjunto de prueba.
        save_path: Ruta para guardar la imagen. Si es None, no guarda.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    for name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random baseline")
    ax.set_title("Curvas ROC — Comparación de Modelos", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_cv_heatmap(cv_df: pd.DataFrame, save_path: str = None):
    """
    Genera un heatmap con los scores medios de validación cruzada.

    Args:
        cv_df: DataFrame con columnas del tipo {metrica}_mean y {metrica}_std.
        save_path: Ruta para guardar la imagen. Si es None, no guarda.
    """
    mean_cols = [c for c in cv_df.columns if c.endswith("_mean")]
    plot_df = cv_df[mean_cols].copy()
    plot_df.columns = [c.replace("_mean", "") for c in mean_cols]
    plt.figure(figsize=(10, 5))
    sns.heatmap(plot_df, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.5)
    plt.title("Validación Cruzada — Scores Medios (5-Fold)", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def save_metrics_csv(metrics_df: pd.DataFrame, filename: str = "metrics_comparison.csv"):
    """
    Exporta un DataFrame de métricas a CSV en results/metrics/.

    Args:
        metrics_df: DataFrame con métricas a exportar.
        filename: Nombre del archivo CSV de salida.
    """
    path = RESULTS_DIR / "metrics" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(path)
    print(f"Guardado: {path}")
