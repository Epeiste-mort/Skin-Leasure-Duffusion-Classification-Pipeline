from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
import os
from pathlib import Path
from datetime import datetime
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule
import ast

def return_params_template():
    UNET_PARAMS = {
        'image_size': 64,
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
        dataset_id: int,
        dataset_comb: list, 
        diff_class: str, 
        dataset_path: str = None):
        
        from airflow_utils.diffusion_tools import DiffusionBase, ImageOnlyDataset
        from torch.utils.data import DataLoader, random_split
        
        dataset_comb = set(ast.literal_eval(dataset_comb))
        dataset_id = int(dataset_id)
        hyperparams = ast.literal_eval(hyperparams)
        batch_size = int(batch_size)
        diff_class = str(diff_class)
        model_name = str(model_name)
        dataset_path = str(dataset_path)
        epochs = int(epochs)
        
        MODELS_DIR = "/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints"
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        diff_base.dataset_path = dataset_path
        diff_base.epochs = epochs
        
        if dataset_comb == {"HAM", "ISIC", "PAD"}:
            dataset_comb = "HAM_ISIC_PAD"
        elif dataset_comb == {"HAM", "PAD"}:
            dataset_comb = "HAM_PAD"
        elif dataset_comb == {"ISIC", "PAD"}:
            dataset_comb = "ISIC_PAD"
        
        if dataset_path is None or dataset_path == "default_path":
            print(f"No dataset path provided. Using data combination: {dataset_comb}. Using default path for dataset_id: {dataset_id}")
            
            dataset_id_path = f"{dataset_comb}/{dataset_id}"
            
            data_to_diffuse = diff_base.data_unload(dataset_id_path, diff_class=diff_class)
        
            full_dataset = ImageOnlyDataset(data_to_diffuse)
            
            if len(full_dataset) < 2:
                raise ValueError("data_to_diffuse must contain at least 2 images to split into train/val")
            
            val_size = max(1, int(0.1 * len(full_dataset)))
            train_size = len(full_dataset) - val_size

            train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0
                )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0
                )
            
            diff_base.model = diff_base.set_model()
            
            diff_base.setup_fit_trainer(
                model=diff_base.model, 
                model_name=model_name, 
                diff_class=diff_class,
                train_loader=train_loader,
                val_loader=val_loader
                )
        else:
            print("Dataset path provided:", dataset_path)
            data_to_diffuse  = diff_base.data_unload(0, diff_class="normal_skin")

            full_dataset = ImageOnlyDataset(data_to_diffuse)
            
            if len(full_dataset) < 2:
                raise ValueError("data_to_diffuse must contain at least 2 images to split into train/val")
            
            val_size = max(1, int(0.1 * len(full_dataset)))
            train_size = len(full_dataset) - val_size

            train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            
            diff_base.model = diff_base.set_model()
            diff_base.setup_fit_trainer(
                model=diff_base.model, 
                model_name=model_name, 
                diff_class="normal_skin",
                train_loader=train_loader,
                val_loader=val_loader
                )
        
        ti.xcom_push(key="model_path", value=os.path.join(MODELS_DIR, diff_class, f"{model_name}.ckpt"))
            
    def _sample_imgs(
        ti,
        model_name: str,
        hyperparams: dict, 
        dataset_id: int, 
        num_samples: int, 
        dataset_path: str = None
        ):
        
        from airflow_utils.diffusion_tools import DiffusionBase, sample # избегаем тяжелых импортов при загрузке DAG
        
        model_path = ti.xcom_pull(
            task_ids="train_diffusion_model",
            key="model_path"
        )
        
        print("Model path for sampling:", model_path)
        
        dataset_id = int(dataset_id)    
        num_samples = int(num_samples)
        hyperparams = ast.literal_eval(hyperparams)
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        diff_base.dataset_path = dataset_path
        
        if dataset_path is None or dataset_path == "default_path":            
            diff_base.load_model(model_path)
            
            sample(diff_base.model, model_name, dataset_id, num_samples=num_samples)
        else:
            model_name = "normal_skin"
            
            diff_base.load_model(model_path)
            
            sample(diff_base.model, model_name, dataset_id, num_samples=num_samples)
            
dag = DAG(
    dag_id="Diffusion",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "model_name": Param(default="diffusion_model", type="string"),
        "hyperparams": Param(default=return_params_template(), type="object"),
        "epochs": Param(default=100, type="integer"),
        "batch_size": Param(default=16, type="integer"),
        "dataset_combination": Param(examples=["HAM", "PAD", "ISIC"], type="array"),
        "dataset_id": Param(default=0, type="integer"),
        "dataset_path": Param(default="default_path", type="string"),
        "diff_class": Param(default="dx_df", type="string"),
        "num_samples": Param(default=5, type="integer"),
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
        "dataset_id": "{{ params.dataset_id }}",
        "diff_class": "{{ params.diff_class }}",
        "dataset_path": "{{ params.dataset_path }}",
        "epochs": "{{ params.epochs }}"
    }
)

SampleDiffusion = PythonOperator(
    task_id="sample_diffusion_model",
    python_callable=Tasks._sample_imgs,
    dag=dag,
    trigger_rule=TriggerRule.ALL_DONE,
    op_kwargs={
        "model_name": "{{ params.model_name }}",
        "num_samples": "{{ params.num_samples }}",
        "dataset_id": "{{ params.dataset_id }}",
        "hyperparams": "{{ params.hyperparams }}"
    }
)

# MonitorDiffusion = BashOperator(
#     task_id="monitor_diffusion",
#     bash_command=(
#         "lsof -ti :6006 | xargs -r kill -9;"
#         "tensorboard --logdir /home/user/projects/CW-pipeline/diffusion_pipe/ddpm_logs/experiment_{{ params.diff_class }} --port 6006"
#         ),
#     dag=dag,
# )

DiffuseModel >> SampleDiffusion
# MonitorDiffusion