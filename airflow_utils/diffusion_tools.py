from imports import *
from glob import glob

from diffusion_pipe.ddpm_demo import DiffusionWrapper, DDPM as DDPMModel
from diffusion_pipe import ddpm_demo

class DiffusionBase():
    def __init__(self):
        self.epochs = 300
        self.params = None
        
        self.dataset_path = None
        self.model = None
    
    def set_model(self):
        return DDPMModel(unet_config=self.params, original_elbo_weight=0.0, l_simple_weight=1.0, loss_type='l2')
    
    @torch.no_grad()
    def img2img_step(self, init_img, strength=0.3, noise=None, return_intermediates=False):
        self.model.eval()
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        init_img = init_img.to(device)

        model_data = self.model 
        
        t_start = int(strength * (model_data.num_timesteps - 1))
        t_start = max(0, min(t_start, model_data.num_timesteps - 1))

        b = init_img.shape[0]
        t = torch.full((b,), t_start, device=device, dtype=torch.long)

        if noise is None:
            noise = torch.randn_like(init_img)

        x_t = model_data.q_sample(init_img, t, noise=noise)

        back_diff = model_data.BackwardDiffusion(model_data)

        return back_diff.run_from_xt(
            x_t,
            t_start,
            return_intermediates=return_intermediates
        )
    
    def load_model(self, model_path):
        resolved_path = model_path

        if not os.path.exists(resolved_path):
            pattern = os.path.splitext(model_path)[0] + "*.ckpt"
            matches = sorted(glob(pattern), key=os.path.getmtime, reverse=True)
            if not matches:
                raise FileNotFoundError(f"Model checkpoint not found at {model_path}...")
            resolved_path = matches[0]

        self.model = DDPMModel.load_from_checkpoint(
            checkpoint_path=resolved_path,
            unet_config=self.params,
            original_elbo_weight=0.0,
            l_simple_weight=1.0,
            loss_type='l2'
        )
        print(f"Model loaded successfully from {resolved_path}...")
    
    def __image_transform(self, data):
        transform = T.Compose([
            T.ToPILImage(),
            T.Lambda(lambda img: img.convert('RGB')),
            T.Resize((self.params['image_size'], self.params['image_size'])),
            T.ToTensor()
        ])
        
        transf_fn = lambda data: torch.stack([transform(x) for x in data])
        
        return transf_fn(data=data)
    
    def data_unload(self, dataset_id, diff_class):
        tanh_squeezing = lambda x: (x * 2) - 1
        
        if dataset_id != 0:
            dataset = torch.load(f'/home/user/projects/CW-pipeline/compressed/{dataset_id}__merged_train.pt', weights_only=False)
            
            class_to_diffuse = list(set(dataset.columns).intersection([diff_class]))
            class_to_diffuse = class_to_diffuse[0]
            
            print(f"Diffusing class '{class_to_diffuse}' from dataset with id {dataset_id}...")
            
            data_to_diffuse = tanh_squeezing(self.__image_transform(dataset[dataset[class_to_diffuse] == 1]['y'].values))
        else:
            if self.dataset_path:
                dataset = torch.load(f'/home/user/projects/CW-pipeline/compressed/{self.dataset_path}', weights_only=False)
                data_to_diffuse = tanh_squeezing(self.__image_transform(dataset.values))
            else:
                raise AttributeError("Neither 'dataset_id' nor 'self.dataset_path' are defined...")
        
        return data_to_diffuse
    
    def setup_fit_trainer(self, model, model_name: str, data_loader: DataLoader):
        logger = pl.loggers.TensorBoardLogger("/home/user/projects/CW-pipeline/diffusion_pipe/ddpm_logs", name="experiment_" + model_name)

        checkpoint = ModelCheckpoint(  # Сохранение нескольких весов модели
            monitor="train/loss_epoch",
            dirpath=f"/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints",  # Путь для сохранения модели
            filename=model_name,
            enable_version_counter=True,  # Не затираем старые веса!
            # auto_insert_metric_name=True, # Сохраняем метрики в названии модели
            save_top_k=1,  
        )
        
        # stopping = EarlyStopping(
        #     monitor="train/loss_epoch",
        #     patience=10,
        #     verbose=True,
        #     mode="min"
        # )

        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator='auto',
            devices=1,
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=True,
            default_root_dir="/home/user/projects/CW-pipeline/diffusion_pipe",
            callbacks=[checkpoint]
        )

        trainer.fit(model, train_dataloaders=data_loader)
        
        return model 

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

class ImageOnlyDataset(Dataset):
    def __init__(self, images):
        self.images = images
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx]
    
def changing_format(img_tensor):
    """Тут мы переводим тензор изображения из формата [C, H, W] в [H, W, C], а также нормализуем пиксели из диапазона [-1, 1] в [0, 1]."""
    img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img = (img + 1.0) / 2.0   # всегда из [-1,1] -> [0,1]
    
    return img.clip(0, 1)

def sample(model, model_name, dataset_id, num_samples=1):
    IMG_SAVING_PATH = f"diffusion_pipe/generations/{dataset_id}__{model_name}/images"
    INTER_SAVING_PATH = f"diffusion_pipe/generations/{dataset_id}__{model_name}/intermediates"
    
    os.makedirs(IMG_SAVING_PATH, exist_ok=True)
    os.makedirs(INTER_SAVING_PATH, exist_ok=True)
    
    model.eval()

    with torch.no_grad():
        final_sample, intermediates = model.sample_step(
            batch_size=num_samples,
            return_intermediates=True
        )

    for i in range(num_samples):
        img = changing_format(final_sample[i])
        
        Image.fromarray((img * 255).astype(np.uint8)).save(f"{IMG_SAVING_PATH}/sample_{i}.png")
    
    for i in range(len(intermediates)):
        img = changing_format(intermediates[i][0])
        
        Image.fromarray((img * 255).astype(np.uint8)).save(f"{INTER_SAVING_PATH}/intermediate_{i}.png")


def load_img_for_ddpm(path, image_size):
    transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor()
    ])

    img = Image.open(path).convert("RGB")

    x = transform(img)       # [C, H, W], значения [0, 1]
    x = x * 2.0 - 1.0        # [0, 1] -> [-1, 1]
    x = x.unsqueeze(0)       # [C, H, W] -> [1, C, H, W]

    return x