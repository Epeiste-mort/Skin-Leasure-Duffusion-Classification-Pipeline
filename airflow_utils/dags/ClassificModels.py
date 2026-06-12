from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.empty import EmptyOperator
import os
from pathlib import Path
from datetime import datetime
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule
import json
import ast

def return_params_template():
    MODELS = ["resnet50", "densenet121", "efficientnet_b0"]
    hyperparams_list = []
    
    for model in MODELS:
        hyperparams = {
        "lr": 1e-4,
        "epochs": 25,
        "batch_size": 16,
        "dropout": 0.1,
        "model_name": None,
        "run_model": True
        }  
        
        hyperparams["model_name"] = model
        hyperparams_list.append(hyperparams)
    
    return hyperparams_list

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def _save_hyperparams(params: dict):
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

    def _prepare_datasets(features, target_class, pipeline_type, id):
            from airflow_utils.preparing_datasets import DatasetSettings
            
            DatasetSettings(features, target_class, pipeline_type, id).setup()
    
    def _model_settings(id, experiment_name, target_class, model_name: str = "resnet50", op_type: str = "train"): 
        from airflow_utils.nn_models_init import dataloaders_define
          
        with open(f"training_metadata/hyperparams/hyperparams_{model_name}.json", 'r') as f:
            hyperparams = json.load(f)
                
        def _run():
            import torch
            from airflow_utils.nn_models_init import train_test__model, SkinClassifier
            from training_metadata.config import StaticCFG, get_criterion
            
            if hyperparams["run_model"] == False:
                return print(f"Model {model_name} has been passed...")
            
            print(f"Applying hyperparameters for {model_name}: lr={hyperparams['lr']}, epochs={hyperparams['epochs']}, batch_size={hyperparams['batch_size']}, dropout={hyperparams['dropout']}...")
            
            datasets = torch.load(f"compressed/{id}__datasets.pt", map_location=torch.device("cuda"), weights_only=False)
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
                    features_num = StaticCFG.MODEL1.fc.in_features          # 2048
                case "densenet121":
                    features_num = StaticCFG.MODEL2.classifier.in_features  # 1920
                case "efficientnet_b0":
                    features_num = StaticCFG.MODEL3.classifier[-1].in_features  # 1280
            
            if op_type == "train":
                model = SkinClassifier(
                    in_features=features_num,
                    criterion=get_criterion(num_targets, num_others),
                    hyperparams=hyperparams,
                    model_name=model_name
                    ).to(StaticCFG.DEVICE) 
                
                print(f"Model {model_name} is defined and moved to device {StaticCFG.DEVICE}...")
            else:
                model_path = os.path.join(f"/home/user/projects/CW-pipeline/training_metadata/checkpoints/{experiment_name}", f"{model_name}__{target_class}.ckpt")
                model = SkinClassifier.load_from_checkpoint(
                    checkpoint_path=model_path, 
                    in_features=features_num,
                    criterion=get_criterion(num_targets, num_others),
                    hyperparams=hyperparams,
                    model_name=model_name
                ).to(StaticCFG.DEVICE)

                print(f"Model {model_name}__{target_class} is defined and moved to device {StaticCFG.DEVICE}...")
            
            train_test__model(
                id,
                model, 
                dataloaders, 
                hyperparams=hyperparams, 
                target_class=target_class,
                experiment_name=experiment_name, 
                op_type=op_type
                )
            
            print(f"Model {model_name} {op_type}ing is finished.")
        
        _run()
                
dag = DAG(
    dag_id="Learning_Pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "hyperparams": Param({f"model_{num+1}":params for num, params in enumerate(return_params_template())}, type="object", title="Setting model parms"),
        "target_class": Param("dx_df", type="string", title="Target class"),
        "pipeline_type": Param("IMAGE_CLASS", type="string", title="Pipeline type"),
        "features": Param(["dx_akiec", "dx_bcc", "dx_mel", "dx_nv", "dx_scc", "dx_sk", "dx_pbk", "dx_vasc", "dx_df", "dx_bkl"], type="array", title="Training features"),
        "experiment_name": Param("experiment_1", type="string", title="Experiment name"),
        "prepare_data": Param(True, type="boolean", title="Prepare data"),
        "dataset_id": Param(0, type="integer", title="Dataset ID")
    },
)

SaveHyperparams = PythonOperator(
    task_id="save_params",
    python_callable=Tasks._save_hyperparams,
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
        "features": "{{ dag_run.conf.get('features', params.features) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TrainResnet50 = PythonOperator(
    task_id="train_resnet50",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "resnet50",
        "op_type": "train",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TestResnet50 = PythonOperator(
    task_id="test_resnet50",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "resnet50",
        "op_type": "test",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TrainDensenet121 = PythonOperator(
    task_id="train_densenet121",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "densenet121",
        "op_type": "train",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TestDensenet121 = PythonOperator(
    task_id="test_densenet121",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "densenet121",
        "op_type": "test",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TrainEfficientnet = PythonOperator(
    task_id="train_efficientnet",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "efficientnet_b0",
        "op_type": "train",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

TestEfficientnet = PythonOperator(
    task_id="test_efficientnet",
    python_callable=Tasks._model_settings,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "efficientnet_b0",
        "op_type": "test",
        "experiment_name": "{{ dag_run.conf.get('experiment_name', params.experiment_name) }}",
        "target_class": "{{ dag_run.conf.get('target_class', params.target_class) }}",
        "id": "{{ dag_run.conf.get('dataset_id', params.dataset_id) }}"
    }
)

IfSetup = ShortCircuitOperator(
    task_id="if_setup",
    python_callable=lambda **ctx: Tasks.if_run("prepare_data", **ctx),
    dag=dag,
    ignore_downstream_trigger_rules=False
)

Tunnel = EmptyOperator(
    task_id="tunnel",
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE
)

# _________________________________________________________________________________ #

IfSetup >> [SaveHyperparams, PrepareDatasets] >> Tunnel

Tunnel >> TrainResnet50 >> TestResnet50 >> TrainDensenet121 >> TestDensenet121 >> TrainEfficientnet >> TestEfficientnet

# _________________________________________________________________________________ #