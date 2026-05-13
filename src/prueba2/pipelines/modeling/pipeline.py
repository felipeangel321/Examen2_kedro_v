from kedro.pipeline import Pipeline, node

from .nodes import train_and_evaluate_classifiers, train_and_evaluate_regressors


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=train_and_evaluate_classifiers,
            inputs=["X_train", "y_train_clf", "X_test", "y_test_clf", "params:modeling"],
            outputs="clf_test_metrics",
            name="train_classifiers_node",
        ),
        node(
            func=train_and_evaluate_regressors,
            inputs=["X_train_reg", "y_train_reg", "X_test_reg", "y_test_reg", "params:modeling"],
            outputs="reg_test_metrics",
            name="train_regressors_node",
        ),
    ])
