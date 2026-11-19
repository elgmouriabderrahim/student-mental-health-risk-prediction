from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.providers.papermill.operators.papermill import PapermillOperator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

default_args = {
    "owner": "student-mental-health-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    dag_id="student_mental_health_pipeline",
    description="Prepare data, train the model, and evaluate it.",
    start_date=datetime(2026, 1, 1),
    schedule="0 2 * * 1",
    catchup=False,
    default_args=default_args,
    tags=["machine-learning"],
) as dag:
    prepare_task = PapermillOperator(
        task_id="prepare_data",
        input_nb=str(NOTEBOOKS_DIR / "02_data_preparation.ipynb"),
        output_nb=str(NOTEBOOKS_DIR / "executed_02_data_preparation.ipynb"),
        parameters={
            "raw_path": str(DATA_DIR / "raw/student_mental_health.csv"),
            "output_dir": str(PROCESSED_DIR),
            "models_dir": str(MODELS_DIR),
        },
        execution_timeout=timedelta(minutes=20),
    )

    train_task = PapermillOperator(
        task_id="train_model",
        input_nb=str(NOTEBOOKS_DIR / "03_model_training_and_comparison.ipynb"),
        output_nb=str(NOTEBOOKS_DIR / "executed_03_model_training_and_comparison.ipynb"),
        parameters={
            "processed_dir": str(PROCESSED_DIR),
            "model_path": str(MODELS_DIR / "mental_health_risk_pipeline.joblib"),
        },
        execution_timeout=timedelta(minutes=20),
    )

    evaluate_task = PapermillOperator(
        task_id="evaluate_model",
        input_nb=str(NOTEBOOKS_DIR / "04_optimization_and_evaluation.ipynb"),
        output_nb=str(NOTEBOOKS_DIR / "executed_04_optimization_and_evaluation.ipynb"),
        parameters={
            "raw_path": str(DATA_DIR / "raw/student_mental_health.csv"),
            "processed_dir": str(PROCESSED_DIR),
            "model_path": str(MODELS_DIR / "mental_health_risk_pipeline.joblib"),
            "metrics_path": str(MODELS_DIR / "model_metrics.json"),
            "matrix_path": str(MODELS_DIR / "confusion_matrix.csv"),
        },
        execution_timeout=timedelta(minutes=20),
    )

    prepare_task >> train_task >> evaluate_task
