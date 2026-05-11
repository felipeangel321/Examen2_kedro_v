from kedro.pipeline import Pipeline, node
from .nodes import drop_columns, impute_numerical_knn, impute_categorical_unknown

def create_pipeline(**kwargs):
    return Pipeline([
        # ── Biased ──
        node(drop_columns,
             inputs=["students_grading_biased", "params:columns_to_drop"],
             outputs="students_grading_biased_dropped"),

        node(impute_numerical_knn,
             inputs=["students_grading_biased_dropped", "params:numerical_cols_impute"],
             outputs="students_grading_biased_num_imputed"),

        node(impute_categorical_unknown,
             inputs=["students_grading_biased_num_imputed", "params:categorical_cols_impute"],
             outputs="students_grading_biased_clean"),

        # ── Performance ──
        node(drop_columns,
             inputs=["students_performance", "params:columns_to_drop"],
             outputs="students_performance_dropped"),

        node(impute_numerical_knn,
             inputs=["students_performance_dropped", "params:numerical_cols_impute"],
             outputs="students_performance_num_imputed"),

        node(impute_categorical_unknown,
             inputs=["students_performance_num_imputed", "params:categorical_cols_impute"],
             outputs="students_performance_clean"),
    ])