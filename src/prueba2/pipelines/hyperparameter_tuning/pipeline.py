from kedro.pipeline import Pipeline, node

from .nodes import run_grid_search, run_random_search


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        # ── Dataset principal ──
        node(
            func=run_grid_search,
            inputs=["X_train", "y_train_clf", "params:modeling"],
            outputs="hyperparameter_grid_results",
            name="grid_search_node",
        ),
        node(
            func=run_random_search,
            inputs=["X_train", "y_train_clf", "params:modeling"],
            outputs="hyperparameter_random_results",
            name="random_search_node",
        ),
        # ── Dataset sesgado ──
        node(
            func=run_grid_search,
            inputs=["X_train_bias", "y_train_clf_bias", "params:modeling"],
            outputs="hyperparameter_grid_results_bias",
            name="grid_search_bias_node",
        ),
        node(
            func=run_random_search,
            inputs=["X_train_bias", "y_train_clf_bias", "params:modeling"],
            outputs="hyperparameter_random_results_bias",
            name="random_search_bias_node",
        ),
    ])
