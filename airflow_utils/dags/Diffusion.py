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

    def _diffuse_data(hyperparams: dict, epochs: int, batch_size: int, dataset_id: int, diff_class: str, dataset_path: str = None):
        from airflow_utils.diffusion_tools import DiffusionBase, ImageOnlyDataset
        from torch.utils.data import DataLoader
        
        dataset_id = int(dataset_id)
        hyperparams = ast.literal_eval(hyperparams)
        batch_size = int(batch_size)
        diff_class = str(diff_class)
        dataset_path = str(dataset_path)
        epochs = int(epochs)
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        diff_base.dataset_path = dataset_path
        diff_base.epochs = epochs
        
        data_to_diffuse = diff_base.data_unload(dataset_id, diff_class=diff_class)
        
        train_loader = DataLoader(ImageOnlyDataset(data_to_diffuse), batch_size=batch_size, shuffle=True)
        
        diff_base.model = diff_base.set_model()
        diff_base.setup_fit_trainer(diff_base.model, diff_class, train_loader)
            
    def _sample_imgs(hyperparams: dict, model_name: str, dataset_id: int, num_samples: int):
        from airflow_utils.diffusion_tools import DiffusionBase, sample # избегаем тяжелых импортов при загрузке DAG
        from ..func import get_files_sorted_by_mtime
        
        CHECKPOINTS_DIR = "/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints/"
        
        dataset_id = int(dataset_id)    
        model_name = str(model_name)
        num_samples = int(num_samples)
        hyperparams = ast.literal_eval(hyperparams)
        
        diff_base = DiffusionBase()
        diff_base.params = hyperparams
        
        models = list(filter(lambda x: model_name in x, get_files_sorted_by_mtime(CHECKPOINTS_DIR)))
        
        if len(models) == 0:
            raise FileNotFoundError(f"No model found with name '{model_name}' in checkpoints directory!")
        
        diff_base.load_model(os.path.join(CHECKPOINTS_DIR, models[0]))
        
        sample(diff_base.model, model_name, dataset_id, num_samples=num_samples)

dag = DAG(
    dag_id="Diffusion",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "hyperparams": Param(default=return_params_template(), type="object"),
        "epochs": Param(default=100, type="integer"),
        "batch_size": Param(default=16, type="integer"),
        "dataset_id": Param(default=0, type="integer"),
        "diff_class": Param(default="dx_df", type="string"),
        "dataset_path": Param(default="default_path", type="string"),
        "num_samples": Param(default=5, type="integer"),
    }
)

DiffuseModel = PythonOperator(
    task_id="train_diffusion_model",
    python_callable=Tasks._diffuse_data,
    dag=dag,
    op_kwargs={
        "hyperparams": "{{ params.hyperparams }}",
        "batch_size": "{{ params.batch_size }}",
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
        "model_name": "{{ params.diff_class }}",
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