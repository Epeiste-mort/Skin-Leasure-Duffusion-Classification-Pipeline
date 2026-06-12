from imports import *
from PIL import ImageOps

from diffusion_pipe.ddpm_demo import DiffusionWrapper, DDPM as DDPMModel
from diffusion_pipe import ddpm_demo

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DiffusionBase():
    def __init__(self):
        self.epochs = 300
        self.params = None
        
        self.dataset_path = None
        self.model = None
    
    def set_model(self):
        return DDPMModel(
            unet_config=self.params, 
            original_elbo_weight=0.0, 
            l_simple_weight=1.0, 
            loss_type='l2'
            ).to(DEVICE)
    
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
        ).to(DEVICE)
        
        print(f"Model loaded successfully from {resolved_path}...")
    
    def __image_transform(self, data):
        transform = T.Compose([
            T.ToPILImage(),
            T.Lambda(lambda img: img.convert('RGB')),
            T.Resize((self.params['image_size'], self.params['image_size'])),
            T.ToTensor()
        ])
        
        transf_fn = lambda data: torch.stack([transform(x) for x in data])
        
        return transf_fn(data)
    
    def data_unload(self, dataset_id_path, diff_class, dataset_comb: list = ["None"]):
        tanh_squeezing = lambda x: (x * 2) - 1
                
        dataset_comb = set(ast.literal_eval(dataset_comb))
                
        if "None" not in dataset_comb:
            if dataset_comb == {"HAM", "ISIC", "PAD"}:
                dataset_comb = "HAM_ISIC_PAD"
            elif dataset_comb == {"HAM", "PAD"}:
                dataset_comb = "HAM_PAD"
            elif dataset_comb == {"ISIC", "PAD"}:
                dataset_comb = "ISIC_PAD"
                
        if dataset_id_path != 0:
            dataset = torch.load(f'/home/user/projects/CW-pipeline/compressed/{dataset_comb}/{dataset_id_path}__merged_train.pt', weights_only=False)
            
            class_to_diffuse = list(set(dataset.columns).intersection([diff_class]))
            class_to_diffuse = class_to_diffuse[0]
            
            print(f"Diffusing class '{class_to_diffuse}' from dataset with id {dataset_id_path}...")
            
            data_to_diffuse = tanh_squeezing(self.__image_transform(dataset[dataset[class_to_diffuse] == 1]['y'].values))
        else:
            if self.dataset_path:
                dataset = torch.load(f'{self.dataset_path}', weights_only=False)
                data_to_diffuse = tanh_squeezing(self.__image_transform(dataset))
            else:
                raise AttributeError("Neither 'dataset_id' nor 'self.dataset_path' are defined...")
        
        del dataset
        return data_to_diffuse.to(DEVICE)
    
    def setup_fit_trainer(self, model, model_name: str, diff_class: str, train_loader: DataLoader, val_loader: DataLoader):
        model_home = f"/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints/{diff_class}"
        
        os.makedirs(model_home, exist_ok=True)
        
        with open(os.path.join(model_home, f"hyperparams_{model_name}.json"), "w") as f:
            json.dump(self.params, f, indent=4)
        
        logger = pl.loggers.TensorBoardLogger(
            save_dir="/home/user/projects/CW-pipeline/diffusion_pipe/ddpm_logs", 
            name="experiment_" + diff_class,
            version=model_name
        )
        
        early_stopping = EarlyStopping(
            monitor="val/loss_simple",
            patience=30,
            min_delta=1e-4,
            mode="min",
            verbose=True
        )
        
        checkpoint = ModelCheckpoint(  # Сохранение нескольких весов модели
            monitor="train/loss_epoch",
            dirpath=f"/home/user/projects/CW-pipeline/diffusion_pipe/checkpoints/{diff_class}",  # Путь для сохранения модели
            filename=model_name,
            enable_version_counter=True,  # Не затираем старые веса!
            # auto_insert_metric_name=True, # Сохраняем метрики в названии модели
            save_top_k=1,  
        )
        
        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator='auto',
            devices=1,
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=True,
            default_root_dir="/home/user/projects/CW-pipeline/diffusion_pipe",
            callbacks=[checkpoint, early_stopping]
        )

        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        
        return model 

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

def load_img_for_ddpm(path, image_size, resize_mode: str = "pad", pad_color=(0, 0, 0)):
    """Load image for DDPM with configurable resize behavior.

    resize_mode:
        - "pad": keep aspect ratio and pad to square (minimal geometric distortion)
        - "crop": keep aspect ratio and center-crop to square
        - "stretch": direct resize to square (can distort)
    """
    transform = T.ToTensor()

    img = Image.open(path).convert("RGB")
    target = (image_size, image_size)

    if resize_mode == "pad":
        img = ImageOps.pad(img, target, method=Image.BICUBIC, color=pad_color)
    elif resize_mode == "crop":
        img = ImageOps.fit(img, target, method=Image.BICUBIC)
    elif resize_mode == "stretch":
        img = img.resize(target, Image.BICUBIC)
    else:
        raise ValueError("resize_mode must be one of: 'pad', 'crop', 'stretch'")

    x = transform(img)       # [C, H, W], значения [0, 1]
    x = x * 2.0 - 1.0        # [0, 1] -> [-1, 1]
    x = x.unsqueeze(0)       # [C, H, W] -> [1, C, H, W]

    return x

def diffuse_frame(
    dataset_path_base: Union[str, list],
    dataset_comb: set,
    diff_base: DiffusionBase,
    diff_class: str,
    batch_size: int,
    model_name: str
):
    
    match isinstance(dataset_path_base, str):
        case True:
            print("Dataset path provided:", dataset_path_base)
            
            data_to_diffuse  = diff_base.data_unload(0, diff_class=diff_class)
                    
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
                diff_class=diff_class,
                train_loader=train_loader,
                val_loader=val_loader
            ) 
        case False:                   
            print(f"No dataset path provided. Using default data path: {dataset_path_base}__merged_train.pt...")
                
            data_to_diffuse = diff_base.data_unload(dataset_path_base, diff_class=diff_class, dataset_comb=dataset_comb)
        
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
