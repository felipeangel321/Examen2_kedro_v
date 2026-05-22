from kedro.pipeline import Pipeline, node

from .nodes import (
    create_target,
    encode_categorical,
    extract_features,
    impute_numerical_knn,
    save_raw_total_score,
    scale_numerical,
    split_data_node,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        # ── Dataset sesgado ──
        node(extract_features,
             inputs="students_grading_biased_clean",
             outputs="students_grading_biased_features"),

        node(save_raw_total_score,
             inputs="students_grading_biased_features",
             outputs="students_grading_biased_raw_score"),

        node(scale_numerical,
             inputs=["students_grading_biased_features",
                     "params:numerical_cols_scale",
                     "params:scaler_type"],
             outputs="students_grading_biased_scaled"),

        node(impute_numerical_knn,
             inputs=["students_grading_biased_scaled", "params:numerical_cols_impute"],
             outputs="students_grading_biased_imputed"),

        node(encode_categorical,
             inputs="students_grading_biased_imputed",
             outputs="students_grading_biased_encoded"),

        node(create_target,
             inputs="students_grading_biased_encoded",
             outputs="students_grading_biased_transformed"),

        node(split_data_node,
             inputs=[
                 "students_grading_biased_transformed",
                 "students_grading_biased_raw_score",
                 "params:modeling",
             ],
             outputs=[
                 "X_train_bias", "X_test_bias",
                 "y_train_clf_bias", "y_test_clf_bias",
                 "X_train_reg_bias", "X_test_reg_bias",
                 "y_train_reg_bias", "y_test_reg_bias",
             ],
             name="split_data_bias_node"),

        # ── Dataset principal ──
        node(extract_features,
             inputs="students_performance_clean",
             outputs="students_performance_features"),

        # Guardar Final_Score ANTES de escalar (target de regresión)
        node(save_raw_total_score,
             inputs="students_performance_features",
             outputs="students_performance_raw_score"),

        node(scale_numerical,
             inputs=["students_performance_features",
                     "params:numerical_cols_scale",
                     "params:scaler_type"],
             outputs="students_performance_scaled"),

        node(impute_numerical_knn,
             inputs=["students_performance_scaled", "params:numerical_cols_impute"],
             outputs="students_performance_imputed"),

        node(encode_categorical,
             inputs="students_performance_imputed",
             outputs="students_performance_encoded"),

        node(create_target,
             inputs="students_performance_encoded",
             outputs="students_performance_transformed"),

        # ── Split train/test ──
        node(split_data_node,
             inputs=[
                 "students_performance_transformed",
                 "students_performance_raw_score",
                 "params:modeling",
             ],
             outputs=[
                 "X_train", "X_test",
                 "y_train_clf", "y_test_clf",
                 "X_train_reg", "X_test_reg",
                 "y_train_reg", "y_test_reg",
             ],
             name="split_data_node"),
    ])
