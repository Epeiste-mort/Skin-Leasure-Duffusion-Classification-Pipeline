import airflow
from airflow import DAG
from datetime import datetime
from airflow.operators.python import ExternalPythonOperator

from airflow_utils.ham_proc import HAM
from airflow_utils.isic_proc import ISIC
from airflow_utils.pad_proc import PAD_UFES

BINARY_PATH = r".venv\Scripts\python.exe"

HamPreprocessor = ExternalPythonOperator(
    task_id="process_ham",
    python=BINARY_PATH,
    python_callable=HAM().run,
    op_kwargs={
        "df_size": "{{ dag_run.conf['df_size'] }}"
    },
    dag=dag
)

IsicPreprocessor = ExternalPythonOperator(
    task_id="process_isic",
    python=BINARY_PATH,
    python_callable=ISIC().run,
    op_kwargs={
        "df_size": "{{ dag_run.conf['df_size'] }}"
    },
    dag=dag
)

PadPreprocessor = ExternalPythonOperator(
    task_id="process_pad-ufes",
    python=BINARY_PATH,
    python_callable=PAD_UFES().run,
    op_kwargs={
        "df_size": "{{ dag_run.conf['df_size'] }}"
    },
    dag=dag
)

with DAG(
    dag_id="Datasets_Combiner",
    start_date=datetime(2024, 1, 1), # Заглушка для иницилизации АОГ
    schedule=None
) as dag:
    [HamPreprocessor, IsicPreprocessor, PadPreprocessor]


