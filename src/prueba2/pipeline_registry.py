from __future__ import annotations
from kedro.pipeline import Pipeline
from prueba2.pipelines.data_cleaning import create_pipeline as cleaning_pipeline
from prueba2.pipelines.data_transformation import create_pipeline as transformation_pipeline

def register_pipelines() -> dict[str, Pipeline]:
    return {
        "data_cleaning": cleaning_pipeline(),
        "data_transformation": transformation_pipeline(),
        "__default__": cleaning_pipeline() + transformation_pipeline()
    }