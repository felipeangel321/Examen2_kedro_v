from kedro.pipeline import Pipeline, node

from .nodes import cross_validate_classifiers, cross_validate_regressors


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        # ── Dataset principal ──
        node(
            func=cross_validate_classifiers,
            inputs=["X_train", "y_train_clf", "params:modeling"],
            outputs="cv_clf_results",
            name="cv_classifiers_node",
        ),
        node(
            func=cross_validate_regressors,
            inputs=["X_train_reg", "y_train_reg", "params:modeling"],
            outputs="cv_reg_results",
            name="cv_regressors_node",
        ),
        # ── Dataset sesgado ──
        node(
            func=cross_validate_classifiers,
            inputs=["X_train_bias", "y_train_clf_bias", "params:modeling"],
            outputs="cv_clf_results_bias",
            name="cv_classifiers_bias_node",
        ),
        node(
            func=cross_validate_regressors,
            inputs=["X_train_reg_bias", "y_train_reg_bias", "params:modeling"],
            outputs="cv_reg_results_bias",
            name="cv_regressors_bias_node",
        ),
    ])
