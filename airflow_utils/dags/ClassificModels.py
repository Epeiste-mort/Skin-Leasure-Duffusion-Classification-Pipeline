from imports import *
from training_metadata.config import StaticCFG, return_params_template
from airflow_utils.preparing_datasets import SLesionDataset, collate_fn

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def _save_hyperparms(params: dict):
        params = ast.literal_eval(params)
        
        items = params.items()
        for _, value in items:
            value: dict
            model_name = value.get("model_name")
            path = f"training_metadata/hyperparams/hyperparams_{model_name}.json"
            with open(path, 'w') as f:
                json.dump(value, f, indent=4)

    def _prepare_datasets(features, target_class, pipeline_type):
            from airflow_utils.preparing_datasets import DatasetSettings
            
            DatasetSettings(features, target_class, pipeline_type).setup()
                
dag = DAG(
    dag_id="Learning_Pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "hyperparams": Param({f"model_{num+1}":params for num, params in enumerate(return_params_template())}, type="object", title="Setting model parms"),
        "target_class": Param("dx_df", type="string", title="Target class"),
        "pipeline_type": Param("IMAGE_CLASS", type="string", title="Pipeline type"),
        "features": Param(StaticCFG.CLASSES, type="array", title="Training features"),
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

# TrainResnet50 = PythonOperator(
#     task_id="train_resnet50",
#     python_callable=lambda: ...
#     dag=dag
# )

# _________________________________________________________________________________ #

[SaveHyperparms, PrepareDatasets]

# _________________________________________________________________________________ #

print(f"DAG {dag.dag_id} has been defined with tasks: save_parms.")