from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import ShortCircuitOperator
from airflow.operators.bash import BashOperator
import os
from pathlib import Path
from datetime import datetime
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule
import ast
import json
from typing import Union
import re

def return_params_template():
    UNET_PARAMS = {
        'image_size': 128,
        'in_channels': 3,
        'model_channels': 64,
        'out_channels': 3,
        'num_res_blocks': 1,
        'attention_resolutions': (8,),
        'dropout': 0.15,
        'channel_mult': (1, 2, 4),
        'use_checkpoint': True,
        'use_scale_shift_norm': True,
        'num_heads': 2
    } 
    
    return UNET_PARAMS

PROJECT_DIR = Path("/home/user/projects/CW-pipeline")
os.chdir(PROJECT_DIR)

print("Current dag directory: " + os.getcwd())

class Tasks:
    def if_run(flag, **context):
        return bool(context["params"][flag])

    def _diffuse_data(
        ti,
        model_name: str,
        hyperparams: dict, 
        epochs: int, 
        batch_size: int, 
        dataset_info: Union[int, str],
        dataset_comb: list, 
        diff_class: str
        ):
        
        from airflow_utils.diffusion_tools import DiffusionBase, diffuse_frame

        MODELS_DIR = "/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints"
        DATASETS_PATH = "/home/user/projects/CW-pipeline/compressed"

        dataset_info_str = str(dataset_info).strip()
        is_int = bool(re.fullmatch(r"[+-]?\d+", dataset_info_str))
        dataset_id = int(dataset_info_str) if is_int else 0
        
        dataset_comb = set(ast.literal_eval(dataset_comb))
        hyperparams = ast.literal_eval(hyperparams)
        batch_size = int(batch_size)
        epochs = int(epochs)
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        
        if is_int:
            if "None" not in dataset_comb:
                if dataset_comb == {"HAM", "ISIC", "PAD"}:
                    dataset_comb = "HAM_ISIC_PAD"
                elif dataset_comb == {"HAM", "PAD"}:
                    dataset_comb = "HAM_PAD"
                elif dataset_comb == {"ISIC", "PAD"}:
                    dataset_comb = "ISIC_PAD"
            
            dataset_path = os.path.join(DATASETS_PATH, dataset_comb, f"{dataset_id}.pt")
            
            diffuse_frame(
                dataset_path_base=dataset_path,
                diff_base=diff_base,
                diff_class=diff_class,
                batch_size=batch_size,
                model_name=model_name
            )
            
        else:
            dataset_path = os.path.join(DATASETS_PATH, f"{dataset_info_str}.pt")  
        
            diff_base.dataset_path = dataset_path
            diff_base.epochs = epochs
            
            diffuse_frame(
                dataset_path_base=dataset_path,
                diff_base=diff_base,
                diff_class=diff_class,
                batch_size=batch_size,
                model_name=model_name
            )
        
        ti.xcom_push(key="model_path", value=os.path.join(MODELS_DIR, diff_class, f"{model_name}.ckpt"))
            
    def _sample_imgs(
        ti,
        model_name: str,
        hyperparams: dict, 
        num_samples: int,
        diff_class: str,
        ):
        
        from airflow_utils.diffusion_tools import DiffusionBase, sample 
        
        model_path = ti.xcom_pull(
            task_ids="train_diffusion_model",
            key="model_path"
        )
        
        print("Model path for sampling:", model_path)
        
        num_samples = int(num_samples)
        hyperparams = ast.literal_eval(hyperparams)
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        
        diff_base.load_model(model_path)
        
        sample(diff_base.model, model_name, diff_class, num_samples=num_samples)
        
    def _fine_tune(
        ti,
        base_model_name: str,
        base_diff_class: str,
        dataset_comb: list,
        target_diff_class: str,
        final_model_name: str,
        epochs: int, 
        batch_size: int, 
        dataset_info: Union[int, str],
        ):
        
        from airflow_utils.diffusion_tools import DiffusionBase, diffuse_frame
        
        batch_size = int(batch_size)
        epochs = int(epochs)
        dataset_id = int(dataset_info)
        
        MODELS_DIR = "/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints"
                    
        diff_base = DiffusionBase()
    
        with open(os.path.join(MODELS_DIR, base_diff_class, f"hyperparams_{base_model_name}.json"), "rb") as f: # !!!!
            base_params = json.load(f) 

        diff_base.params = base_params
        diff_base.load_model(os.path.join(MODELS_DIR, base_diff_class, f"{base_model_name}.ckpt"))
        diff_base.epochs = epochs
               
        diffuse_frame(
            dataset_path_base=dataset_id,
            dataset_comb=dataset_comb,
            diff_base=diff_base,
            diff_class=target_diff_class,
            batch_size=batch_size,
            model_name=final_model_name
        )
        
        ti.xcom_push(key="model_path", value=os.path.join(MODELS_DIR, target_diff_class, f"{final_model_name}.ckpt"))
         
dag = DAG(
    dag_id="Diffusion",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "fine_tune": Param(default=False, type="boolean"),
        "train_diffusion": Param(default=True, type="boolean"),
        "model_name": Param(default="diffusion_model", type="string"),
        "dataset_combination": Param(examples=["HAM", "PAD", "ISIC", "None"], type="array"),
        "dataset_info": Param(default=0, type="string"),
        "diff_class": Param(default="default_class", type="string"),
        "base_model_name": Param(default="diffusion_model", type="string", section="Diffusion tuning options"),
        "base_diff_class": Param(default="default_class", type="string", section="Diffusion tuning options"),
        "hyperparams": Param(default=return_params_template(), type="object", section="Diffusion training options"),
        "epochs": Param(default=100, type="integer", section="Diffusion training options"),
        "batch_size": Param(default=16, type="integer", section="Diffusion training options"),
        "num_samples": Param(default=5, type="integer", section="Diffusion training options")
    }
)

DiffuseModel = PythonOperator(
    task_id="train_diffusion_model",
    python_callable=Tasks._diffuse_data,
    dag=dag,
    op_kwargs={
        "model_name": "{{ params.model_name }}",
        "hyperparams": "{{ params.hyperparams }}",
        "batch_size": "{{ params.batch_size }}",
        "dataset_comb": "{{ params.dataset_combination }}",
        "dataset_info": "{{ params.dataset_info }}",
        "diff_class": "{{ params.diff_class }}",
        "epochs": "{{ params.epochs }}"
    }
)

IfTrain = ShortCircuitOperator(
    task_id="if_train",
    python_callable=Tasks.if_run,
    op_kwargs={"flag": "train_diffusion"},
    dag=dag
)

SampleDiffusionTrain = PythonOperator(
    task_id="sample_diffusion_train",
    python_callable=Tasks._sample_imgs,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "{{ params.model_name }}",
        "num_samples": "{{ params.num_samples }}",
        "diff_class": "{{ params.diff_class }}",
        "hyperparams": "{{ params.hyperparams }}"
    }
)

SampleDiffusionTune = PythonOperator(
    task_id="sample_diffusion_tune",
    python_callable=Tasks._sample_imgs,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "{{ params.model_name }}",
        "num_samples": "{{ params.num_samples }}",
        "diff_class": "{{ params.diff_class }}",
        "hyperparams": "{{ params.hyperparams }}"
    }
)


IfFineTune = ShortCircuitOperator(
    task_id="if_fine_tune",
    python_callable=Tasks.if_run,
    op_kwargs={"flag": "fine_tune"},
    dag=dag
)

FineTune = PythonOperator(
    task_id="fine_tune",
    python_callable=Tasks._fine_tune,
    dag=dag,
    op_kwargs={
        "base_model_name": "{{ params.base_model_name }}",
        "base_diff_class": "{{ params.base_diff_class }}",
        "dataset_comb": "{{ params.dataset_combination }}",
        "dataset_info": "{{ params.dataset_info }}",
        "target_diff_class": "{{ params.diff_class }}",
        "final_model_name": "{{ params.model_name }}",
        "epochs": "{{ params.epochs }}",
        "batch_size": "{{ params.batch_size }}"
    }
)

IfTrain >> DiffuseModel >> SampleDiffusionTrain

IfFineTune >> FineTune >> SampleDiffusionTune
