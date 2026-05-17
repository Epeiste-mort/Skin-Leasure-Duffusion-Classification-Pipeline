from airflow import DAG
from airflow.operators.python import PythonOperator
import os
from pathlib import Path
from datetime import datetime

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def test_task(**kwargs):
        print(kwargs)

dag = DAG(
    dag_id="Test",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
)

PythonTest = PythonOperator(
    task_id="test_task",
    python_callable=Tasks.test_task,
    dag=dag
)

PythonTest