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
    # PCA identifica cuántas componentes capturan el 95% de la varianza total.
    # Este umbral sirve para decidir el n_components óptimo en KMeans y DBSCAN:
    # trabajar en el espacio completo (~30 features) hace que las distancias
    # euclídeas sean menos informativas (maldición de la dimensionalidad).
    n_comp = min(params.get("pca_n_components", 15), X_train.shape[1])
    pca    = PCA(n_components=n_comp, random_state=params.get("random_state", 42))
    pca.fit(X_train)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_95   = int(np.searchsorted(cumvar, 0.95)) + 1
    logger.info("PCA: %d componentes explican >=95%% de la varianza", n_95)

    return pd.DataFrame({
        "Componente":          range(1, n_comp + 1),
        "Varianza_Explicada":  pca.explained_variance_ratio_.round(4),
        "Varianza_Acumulada":  cumvar.round(4),
    })


def run_kmeans_clustering(
    X_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    # PCA previo reduce el espacio antes del clustering por dos razones:
    # 1) Las distancias euclídeas en alta dimensión son menos discriminativas.
    # 2) Reduce el costo computacional de KMeans (n_init=10 ejecuciones por k).
    # Se evalúan k=2..k_max con dos criterios complementarios:
    # - Inercia (método del codo): punto donde agregar k no reduce significativamente
    #   la compacidad de los clusters.
    # - Silhouette Score: mide cohesión interna vs. separación entre clusters.
    #   Valor > 0.5 indica estructura bien definida; < 0.2 indica solapamiento.
    rs       = params.get("random_state", 42)
    k_max    = params.get("kmeans_k_max", 9)
    pca_comp = params.get("pca_n_components", 15)

    pca       = PCA(n_components=min(pca_comp, X_train.shape[1]), random_state=rs)
    X_reduced = pca.fit_transform(X_train)

    rows = []
    for k in range(2, k_max + 1):
        km     = KMeans(n_clusters=k, random_state=rs, n_init=10)
        labels = km.fit_predict(X_reduced)
        sil    = silhouette_score(X_reduced, labels)
        rows.append({
            "k":          k,
            "Inertia":    round(km.inertia_, 2),
            "Silhouette": round(float(sil), 4),
        })
        logger.info("KMeans k=%d: inertia=%.0f, silhouette=%.4f", k, km.inertia_, sil)

    return pd.DataFrame(rows)


def run_dbscan_clustering(
    X_train: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    # DBSCAN no requiere especificar el número de clusters a priori y es
    # robusto a outliers (los marca como ruido, clase -1). A diferencia de
    # KMeans, puede detectar clusters de forma arbitraria.
    # Se usa PCA con menos componentes que KMeans (dbscan_pca_components=5)
    # porque DBSCAN es especialmente sensible a la dimensionalidad: con más
    # de ~10 dimensiones los vecinos se vuelven equidistantes y eps pierde sentido.
    # Se evalúan 5 combinaciones eps/min_samples porque no existe un método
    # analítico directo para seleccionarlos (a diferencia del codo en KMeans).
    rs       = params.get("random_state", 42)
    pca_comp = params.get("dbscan_pca_components", 5)

    pca       = PCA(n_components=min(pca_comp, X_train.shape[1]), random_state=rs)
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
        db        = DBSCAN(eps=cfg["eps"], min_samples=cfg["min_samples"])
        labels    = db.fit_predict(X_reduced)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise    = int((labels == -1).sum())
        # Silhouette solo es calculable cuando hay al menos 2 clusters;
        # si todos los puntos son ruido o un único cluster, retorna -1.
        sil = float(silhouette_score(X_reduced, labels)) if n_clusters > 1 else -1.0
        rows.append({
            "eps":         cfg["eps"],
            "min_samples": cfg["min_samples"],
            "Clusters":    n_clusters,
            "Ruido":       n_noise,
            "Silhouette":  round(sil, 4),
        })
        logger.info(
            "DBSCAN eps=%.1f min=%d: %d clusters, %d ruido, silhouette=%.4f",
            cfg["eps"], cfg["min_samples"], n_clusters, n_noise, sil,
        )

    return pd.DataFrame(rows)
