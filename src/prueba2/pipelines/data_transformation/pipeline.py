from kedro.pipeline import Pipeline, node

from .nodes import (
    create_target,
    encode_categorical,
    extract_features,
    save_raw_total_score,
    scale_numerical,
    split_data_node,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        # ── Dataset sesgado (solo transformación, sin split) ──
        node(extract_features,
             inputs="students_grading_biased_clean",
             outputs="students_grading_biased_features"),

        node(scale_numerical,
             inputs=["students_grading_biased_features", "params:numerical_cols_scale"],
             outputs="students_grading_biased_scaled"),

        node(encode_categorical,
             inputs="students_grading_biased_scaled",
             outputs="students_grading_biased_encoded"),

        node(create_target,
             inputs="students_grading_biased_encoded",
             outputs="students_grading_biased_transformed"),

        # ── Dataset principal: transformación ──
        node(extract_features,
             inputs="students_performance_clean",
             outputs="students_performance_features"),

        # Guarda Total_Score original ANTES de escalar (target de regresión)
        node(save_raw_total_score,
             inputs="students_performance_features",
             outputs="students_performance_raw_score"),

        node(scale_numerical,
             inputs=["students_performance_features", "params:numerical_cols_scale"],
             outputs="students_performance_scaled"),

        node(encode_categorical,
             inputs="students_performance_scaled",
             outputs="students_performance_encoded"),

        node(create_target,
             inputs="students_performance_encoded",
             outputs="students_performance_transformed"),

        # ── Split train/test (clasificación + regresión) ──
        node(split_data_node,
             inputs=[
                 "students_performance_transformed",
                 "students_performance_raw_score",
                 "params:modeling",
             ],
             outputs=[
                 "X_train",
                 "X_test",
                 "y_train_clf",
                 "y_test_clf",
                 "X_train_reg",
                 "X_test_reg",
                 "y_train_reg",
                 "y_test_reg",
             ],
             name="split_data_node"),
    ])
