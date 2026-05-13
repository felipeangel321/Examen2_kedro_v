"""
Pipeline de aprendizaje no supervisado.

Técnicas implementadas:
  - PCA: reducción de dimensionalidad con análisis de varianza explicada.
    Permite identificar cuántas componentes capturan el 95% de la varianza.
  - KMeans: clustering con método del codo e índice Silhouette para k=2..8.
    Silhouette score > 0.5 indica cohesión adecuada.
  - DBSCAN: clustering basado en densidad, robusto a outliers.
    Se evalúan múltiples combinaciones eps/min_samples sobre datos reducidos con PCA.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


def run_pca_analysis(
    X_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Análisis de componentes principales (PCA).

    Ajusta PCA sobre el conjunto de entrenamiento y calcula la varianza
    explicada acumulada por componente. Identifica el número mínimo de
    componentes necesarias para explicar el 95% de la varianza total.

    Args:
        X_train: Features de entrenamiento (ya escaladas).
        params: Diccionario params:modeling con pca_n_components.

    Returns:
        DataFrame con varianza explicada y varianza acumulada por componente.
    """
    n_comp = min(params.get("pca_n_components", 15), X_train.shape[1])
    pca = PCA(n_components=n_comp, random_state=params.get("random_state", 42))
    pca.fit(X_train)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumvar, 0.95)) + 1
    logger.info("PCA: %d componentes explican >=95%% de la varianza", n_95)

    return pd.DataFrame({
        "Componente": range(1, n_comp + 1),
        "Varianza_Explicada": pca.explained_variance_ratio_.round(4),
        "Varianza_Acumulada": cumvar.round(4),
    })


def run_kmeans_clustering(
    X_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Clustering KMeans con método del codo y Silhouette Score.

    Evalúa k de 2 a k_max. El método del codo identifica el punto donde
    la reducción de inercia se estabiliza (disminución marginal). El índice
    Silhouette confirma la cohesión y separación de los clusters.
    Un Silhouette Score máximo indica el k óptimo.

    Args:
        X_train: Features de entrenamiento (ya escaladas).
        params: Diccionario params:modeling con random_state y kmeans_k_max.

    Returns:
        DataFrame con inercia y Silhouette Score para cada k.
    """
    rs = params.get("random_state", 42)
    k_max = params.get("kmeans_k_max", 9)
    pca_comps = params.get("pca_n_components", 15)

    pca = PCA(n_components=min(pca_comps, X_train.shape[1]), random_state=rs)
    X_reduced = pca.fit_transform(X_train)

    rows = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, random_state=rs, n_init=10)
        labels = km.fit_predict(X_reduced)
        sil = silhouette_score(X_reduced, labels)
        rows.append({
            "k": k,
            "Inertia": round(km.inertia_, 2),
            "Silhouette": round(float(sil), 4),
        })
        logger.info("KMeans k=%d: inertia=%.0f, silhouette=%.4f", k, km.inertia_, sil)

    return pd.DataFrame(rows)


def run_dbscan_clustering(
    X_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """
    Clustering DBSCAN con búsqueda de hiperparámetros eps/min_samples.

    DBSCAN no requiere especificar el número de clusters a priori y es
    robusto a outliers (puntos marcados como ruido). El parámetro eps
    (radio de vecindad) se selecciona mediante el K-Distance Plot:
    se ordena la distancia al k-ésimo vecino más cercano y se busca
    el 'codo' de la curva.

    Se evalúan 5 combinaciones eps/min_samples sobre los datos reducidos
    con PCA (componentes = pca_n_components) para reducir el costo
    computacional del cálculo de distancias.

    Args:
        X_train: Features de entrenamiento (ya escaladas).
        params: Diccionario params:modeling con random_state y dbscan_pca_components.

    Returns:
        DataFrame con número de clusters, puntos de ruido y Silhouette Score
        para cada configuración eps/min_samples.
    """
    rs = params.get("random_state", 42)
    pca_comps = params.get("dbscan_pca_components", 5)

    pca = PCA(n_components=min(pca_comps, X_train.shape[1]), random_state=rs)
    X_reduced = pca.fit_transform(X_train)

    configs = [
        {"eps": 0.5, "min_samples": 5},
        {"eps": 0.8, "min_samples": 5},
        {"eps": 1.0, "min_samples": 5},
        {"eps": 1.0, "min_samples": 10},
        {"eps": 1.5, "min_samples": 5},
    ]

    rows = []
    for cfg in configs:
        db = DBSCAN(eps=cfg["eps"], min_samples=cfg["min_samples"])
        labels = db.fit_predict(X_reduced)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        sil = float(silhouette_score(X_reduced, labels)) if n_clusters > 1 else -1.0
        rows.append({
            "eps": cfg["eps"],
            "min_samples": cfg["min_samples"],
            "Clusters": n_clusters,
            "Ruido": n_noise,
            "Silhouette": round(sil, 4),
        })
        logger.info(
            "DBSCAN eps=%.1f min=%d: %d clusters, %d ruido, silhouette=%.4f",
            cfg["eps"], cfg["min_samples"], n_clusters, n_noise, sil,
        )

    return pd.DataFrame(rows)
