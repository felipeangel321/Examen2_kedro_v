from kedro.pipeline import Pipeline, node

from .nodes import run_grid_search, run_random_search


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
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
    ])
