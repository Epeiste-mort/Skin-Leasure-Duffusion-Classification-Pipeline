from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
import os
from pathlib import Path
from datetime import datetime
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def if_run(flag, **context):
        return bool(context["params"][flag])

    def _ham_task(df_size: int, plot_distr: bool = False):
        from airflow_utils.ham_proc import HAM # избегаем тяжелых импортов при загрузке DAG
        
        return HAM().run(df_size=df_size, plot_distr=plot_distr)

    def _isic_task(df_size: int, plot_distr: bool = False):
        from airflow_utils.isic_proc import ISIC # избегаем тяжелых импортов при загрузке DAG
        
        return ISIC().run(df_size=df_size, plot_distr=plot_distr)

    def _pad_task(df_size: int, plot_distr: bool = False):
        from airflow_utils.pad_proc import PAD_UFES # избегаем тяжелых импортов при загрузке DAG
        
        return PAD_UFES().run(df_size=df_size, plot_distr=plot_distr)

    def _merge_task(**kwargs):
        from airflow_utils.merging_df import Merger 
        
        merge_dict = Merger().run()
        
        ti = kwargs["ti"]
        ti.xcom_push(key="rare_classes", value=merge_dict["rare_classes"])
        ti.xcom_push(key="overall_size", value=merge_dict["overall_size"])
        
        return merge_dict

    def _augment_task(cycles: int, plot_distr: bool, thresholds: dict, **kwargs):
        from airflow_utils.augmenting_df import Augmentor
        
        ti = kwargs["ti"]
        rare_classes = ti.xcom_pull(key="rare_classes", task_ids="merge_datasets")
            
        return Augmentor().run(cycles=cycles, plot_distr=plot_distr, thresholds=thresholds, rare_classes=rare_classes) 
    
    def _scatter_pics(**kwargs):
        from airflow_utils.preparing_datasets import saving_pics
        PIC_DIR = "dumps/pics"
        
        ti = kwargs["ti"]
        overall_size = ti.xcom_pull(key="overall_size", task_ids="merge_datasets")
        
        saving_pics(PIC_DIR, threshold=25, datasets_id=overall_size)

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
        "aug_cycles": Param(1, type="integer", title="Augmentation cycles"),
        "thresholds": Param({"dx_vasc": 0.5, "dx_bkl": 0.5, "dx_df": 0.5}, type="object", title="Augmentation thresholds"),
        "augment_data": Param(False, type="boolean", title="Augment data"),
        "plot_distr": Param(True, type="boolean", title="Plot distribution"),
        "if_scatter": Param(True, type="boolean", title="Scatter pictures"),
    },
)
   
CheckHam = ShortCircuitOperator(
    task_id="check_ham",
    python_callable=lambda **ctx: Tasks.if_run("run_ham", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)
   
HamPreprocessor = PythonOperator(
    task_id="process_ham",
    python_callable=Tasks._ham_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) }}"
    },
)

CheckIsic = ShortCircuitOperator(
    task_id="check_isic",
    python_callable=lambda **ctx: Tasks.if_run("run_isic", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

IsicPreprocessor = PythonOperator(
    task_id="process_isic",
    python_callable=Tasks._isic_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) }}"
    },
)

CheckPad = ShortCircuitOperator(
    task_id="check_pad",
    python_callable=lambda **ctx: Tasks.if_run("run_pad", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

PadPreprocessor = PythonOperator(
    task_id="process_pad",
    python_callable=Tasks._pad_task,
    dag=dag,
    op_kwargs={
        "df_size": "{{ dag_run.conf.get('df_size', params.df_size) }}",
        "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) }}"
    },
)

MergeProcessor = PythonOperator(
    task_id="merge_datasets",
    python_callable=Tasks._merge_task,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE_MIN_ONE_SUCCESS
)

IfAugment = ShortCircuitOperator(
    task_id="if_augment",
    python_callable=lambda **ctx: Tasks.if_run("augment_data", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

AugmentProcessor = PythonOperator(
    task_id="augment_datasets",
    python_callable=Tasks._augment_task,
    dag=dag,
    op_kwargs={
    "cycles": "{{ dag_run.conf.get('aug_cycles', params.aug_cycles) }}",
    "plot_distr": "{{ dag_run.conf.get('plot_distr', params.plot_distr) }}",
    "thresholds": "{{ dag_run.conf.get('thresholds', params.thresholds) }}"
    },
)

ScatterPics = PythonOperator(
    task_id="scatter_pics",
    python_callable=Tasks._scatter_pics,
    dag=dag,
    trigger_rule=TriggerRule.NONE_FAILED
)

# _________________________________________________________________________________ #

CheckHam >> HamPreprocessor
CheckIsic >> IsicPreprocessor
CheckPad >> PadPreprocessor

[HamPreprocessor, IsicPreprocessor, PadPreprocessor] >> MergeProcessor >> IfAugment >> AugmentProcessor >> ScatterPics

# _________________________________________________________________________________ #

print(f"DAG {dag.dag_id} has been defined with tasks: process_ham, process_isic, process_pad_ufes, merge_datasets, augment_datasets.")
