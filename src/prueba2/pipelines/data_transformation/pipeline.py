from kedro.pipeline import Pipeline, node
from .nodes import scale_numerical, encode_categorical, extract_features, create_target

def create_pipeline(**kwargs):
    return Pipeline([
        # ── Biased ──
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

        # ── Performance ──
        node(extract_features,
             inputs="students_performance_clean",
             outputs="students_performance_features"),

        node(scale_numerical,
             inputs=["students_performance_features", "params:numerical_cols_scale"],
             outputs="students_performance_scaled"),

        node(encode_categorical,
             inputs="students_performance_scaled",
             outputs="students_performance_encoded"),

        node(create_target,
             inputs="students_performance_encoded",
             outputs="students_performance_transformed"),
    ])