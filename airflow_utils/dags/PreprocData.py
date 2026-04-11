import json
from datetime import datetime
from pathlib import Path
import os

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator, ShortCircuitOperator
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule

PROJECT_DIR = Path("/home/user/projects/CW-Pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

def if_run(flag, **context):
    return bool(context["params"][flag])

def _ham_task(df_size: int, plot_distr: bool = False, augment_data: bool = False):
    from airflow_utils.ham_proc import HAM # избегаем тяжелых импортов при загрузке DAG
    return HAM().run(df_size=df_size, plot_distr=plot_distr, augment_data=augment_data)


def _isic_task(df_size: int, plot_distr: bool = False, augment_data: bool = False):
    from airflow_utils.isic_proc import ISIC # избегаем тяжелых импортов при загрузке DAG
    return ISIC().run(df_size=df_size, plot_distr=plot_distr, augment_data=augment_data)


def _pad_task(df_size: int, plot_distr: bool = False, augment_data: bool = False):
    from airflow_utils.pad_proc import PAD_UFES # избегаем тяжелых импортов при загрузке DAG
    return PAD_UFES().run(df_size=df_size, plot_distr=plot_distr, augment_data=augment_data)

def _merge_task():
    from airflow_utils.merging_df import Merger # избегаем тяжелых импортов при загрузке DAG
    return Merger().run()

dag = DAG(
    dag_id="Datasets_Combiner",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "run_ham": Param(True, type="boolean", title="Run HAM"),
        "run_isic": Param(True, type="boolean", title="Run ISIC"),
        "run_pad": Param(True, type="boolean", title="Run PAD-UFES"),
        "df_size": Param(500, type="integer", title="Dataset size"),
        "augment_data": Param(True, type="boolean", title="Augment data"),
        "plot_distr": Param(True, type="boolean", title="Plot distribution"),
    },
    )
   
CheckHam = ShortCircuitOperator(
    task_id="check_ham",
    python_callable=lambda **ctx: if_run("run_ham", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)
   
HamPreprocessor = PythonOperator(
    task_id="process_ham",
    python_callable=_ham_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) if dag_run else params.df_size }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) if dag_run else params.plot_distr }}",
        "augment_data": "{{ dag_run.conf.get('augment_data', params.augment_data) if dag_run else params.augment_data }}",
    },
)

CheckIsic = ShortCircuitOperator(
    task_id="check_isic",
    python_callable=lambda **ctx: if_run("run_isic", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

IsicPreprocessor = PythonOperator(
    task_id="process_isic",
    python_callable=_isic_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) if dag_run else params.df_size }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) if dag_run else params.plot_distr }}",
        "augment_data": "{{ dag_run.conf.get('augment_data', params.augment_data) if dag_run else params.augment_data }}"
    },
)

CheckPad = ShortCircuitOperator(
    task_id="check_pad",
    python_callable=lambda **ctx: if_run("run_pad", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

PadPreprocessor = PythonOperator(
    task_id="process_pad",
    python_callable=_pad_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) if dag_run else params.df_size }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) if dag_run else params.plot_distr }}",
        "augment_data": "{{ dag_run.conf.get('augment_data', params.augment_data) if dag_run else params.augment_data }}"
    },
)

MergeProcessor = PythonOperator(
    task_id="merge_datasets",
    python_callable=_merge_task,
    dag=dag,
    trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS
)

# _________________________________________________________________________________ #

CheckHam >> HamPreprocessor
CheckIsic >> IsicPreprocessor
CheckPad >> PadPreprocessor

[HamPreprocessor, IsicPreprocessor, PadPreprocessor] >> MergeProcessor

# _________________________________________________________________________________ #

print(f"DAG {dag.dag_id} has been defined with tasks: process_ham, process_isic, process_pad_ufes, merge_datasets.")
