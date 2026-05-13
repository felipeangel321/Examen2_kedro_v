from kedro.pipeline import Pipeline, node

from .nodes import run_dbscan_clustering, run_kmeans_clustering, run_pca_analysis


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=run_pca_analysis,
            inputs=["X_train", "params:modeling"],
            outputs="pca_variance_results",
            name="pca_node",
        ),
        node(
            func=run_kmeans_clustering,
            inputs=["X_train", "params:modeling"],
            outputs="kmeans_results",
            name="kmeans_node",
        ),
        node(
            func=run_dbscan_clustering,
            inputs=["X_train", "params:modeling"],
            outputs="dbscan_results",
            name="dbscan_node",
        ),
    ])
