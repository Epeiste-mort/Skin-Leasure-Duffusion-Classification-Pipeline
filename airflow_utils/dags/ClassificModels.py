from airflow_utils.nn_models_init import SkinClassifier
from imports import *
from training_metadata.config import StaticCFG, return_params_template, get_criterion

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

    def if_run(flag, **context):
        return bool(context["params"][flag])

    def _prepare_datasets(features, target_class, pipeline_type):
            from airflow_utils.preparing_datasets import DatasetSettings
            
            DatasetSettings(features, target_class, pipeline_type).setup()
    
    def _model_define(model_name: str = "resnet50"): 
        from airflow_utils.nn_models_init import dataloaders_define
          
        with open(f"training_metadata/hyperparams/hyperparams_{model_name}.json", 'r') as f:
            hyperparams = json.load(f)
        
        print(f"Hyperparameters for {model_name} are set: {hyperparams}.")
        
        def _train_model(experiment_name):
            from airflow_utils.nn_models_init import train_test__model, SkinClassifier
            nonlocal hyperparams, model_name
            
            datasets = torch.load(f"compressed/datasets.pt", map_location=torch.device("cuda"), weights_only=False)
            print(f"Datasets for {model_name} are loaded. Proceeding to the next stage...")
            
            dataloaders = dataloaders_define(hyperparams, datasets["train"], datasets["val"], datasets["test"])
            
            StaticCFG.models_load() # пока что оставим тут, но нужно будет выделить в отдельный таск
            # и сохранить путь к моделям
            
            with open("training_metadata/data_num.json", 'r') as f:
                data_num = json.load(f)
                
                num_targets = data_num.get("num_targets")
                num_others = data_num.get("num_others")
            
            match model_name:
                case "resnet50":
                    features_num = StaticCFG.MODEL1.fc.in_features
                case "densenet201":
                    features_num = StaticCFG.MODEL2.classifier.in_features
                case "efficientnet_v2_l":
                    features_num = StaticCFG.MODEL3.classifier.in_features
            
            model = SkinClassifier(
                in_features=features_num,
                criterion=get_criterion(num_targets, num_others),
                model_name=model_name
                ).to(StaticCFG.DEVICE)
            
            print(f"Model {model_name} is defined and moved to device {StaticCFG.DEVICE}...")   
            
            train_test__model(
                model, 
                dataloaders, 
                hyperparms=hyperparams, 
                experiment_name=experiment_name, 
                op_type="train"
                )
            
            print(f"Model {model_name} training is finished.")
        
        return _train_model
                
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
        "experiment_name": Param("experiment_1", type="string", title="Experiment name"),
        "prepare_data": Param(True, type="boolean", title="Prepare data"),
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
    python_callable=Tasks._model_define("resnet50"),
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}"
    }
)

IfSetup = ShortCircuitOperator(
    task_id="if_setup",
    python_callable=lambda **ctx: Tasks.if_run("prepare_data", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

# _________________________________________________________________________________ #

IfSetup >> [SaveHyperparms, PrepareDatasets] >> TrainResnet50

# _________________________________________________________________________________ #

print(f"DAG {dag.dag_id} has been defined with tasks: save_parms, prepare_datasets, train_resnet50.")