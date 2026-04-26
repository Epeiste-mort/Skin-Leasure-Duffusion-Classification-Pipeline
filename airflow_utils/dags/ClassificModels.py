from imports import *
from training_metadata.config import hyperparms, config_data
from preparing_datasets import SLesionDataset, collate_fn

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def _save_hyperparms(params: dict):
        items = params.items()
        for _, value in items:
            value: dict
            model_name = value.get("model_name")
            path = f"training_metadata/hyperparams_{model_name}.json"
            with open(path, 'w') as f:
                json.dump(value, f, indent=4)

    def _prepare_datasets(**kwargs)
            from preparing_datasets import DatasetSettings
            params = ... # тут мы читаем параметры 
            updated_params = DatasetSettings(features, target_class, pipeline_type, params).setup()
            model_name = parm_value.get("model_name")
            ti = kwargs["ti"]

dag = DAG(
    dag_id="Learning_Pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "hyperparams": Param({"model_1":hyperparms}, type="object", title="Setting model parms"),
        "target_class": Param("dx_df", type="string", title="Target class"),
        "pipeline_type": Param("IMAGE_GEN", type="string", title="Pipeline type"),
        "features": Param(config_data.CLASSES, type="array", title="Training features"),
    },
)

SaveHyperparms = PythonOperator(
    task_id="save_parms",
    python_callable=Tasks._save_hyperparms,
    dag=dag,
    op_kwargs={
        "params": "{{ dag_run.conf.get('hyperparams', params.hyperparams) }}"
    }
)

PrepareDatasets = PythonOperator(
    task_id="prepare_datasets",
    python_callable=Tasks._prepare_datasets,
    dag=dag,
    op_kwargs={
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "pipeline_type": "{{ dag_run.conf.get('pipeline_type', params.pipeline_type) }}",
        "features": "{{ dag_run.conf.get('features', params.features) }}"
    }
)

TrainResnet50 = PythonOperator(
    task_id="train_resnet50",
    python_callable=lambda: ...
    dag=dag
)

# _________________________________________________________________________________ #

SaveHyperparms >> PrepareDatasets >> [TrainResnet50]

# _________________________________________________________________________________ #

print(f"DAG {dag.dag_id} has been defined with tasks: save_parms.")