from imports import *
from training_metadata.config import StaticCFG
from airflow_utils.func import to_pil

def saving_pics(path, datasets_id: int, threshold: int = 30):
    to_pil = T.ToPILImage()
    merged_train = torch.load(f'/home/user/projects/CW-pipeline/compressed/{datasets_id}__merged_train.pt', weights_only=False)
    
    for column in merged_train.columns:
        if "dx_" in column:        
            arr = merged_train[merged_train[column] == 1]['y'].values
            dx_path = os.path.join(path, column)
            
            def save():
                nonlocal arr
                
                for i, img in enumerate(arr):
                    
                    if i <= threshold:
                        pic = to_pil(img)
                        pic.save(dx_path + f"/img_{i}.png")
                        
                        print(f"Saved {dx_path}/img_{i}.png")
                    
                    else:
                        break
            
            if os.path.exists(dx_path):
                save()
            else:
                os.makedirs(dx_path)
                save()

class SLesionDataset(Dataset):
    def __init__(
        self,
        data_path, 
        features: list[str], # переданные классы для обучения
        target_class: list[str], 
        pipeline_type: str,
        bypass_others: bool = True, 
        classes_filter: bool = True
        ):
        
        self.pipeline_type = pipeline_type
        self.data_path = data_path
        self.target_class = target_class
        
        self.data = torch.load(data_path, map_location=torch.device("cuda"), weights_only=False)
        self.features = self.data.columns.intersection(ast.literal_eval(features)).tolist()
        
        if bypass_others:
            self.data = self.data.loc[:, ~self.data.columns.isin(StaticCFG.OTHERS)]
        
        if classes_filter and pipeline_type == "IMAGE_CLASS":
            self._filtering_classes(self.features, target_class)
      
    def _filtering_classes(self, classes, target):
        self.data["others"] = self.data[classes].sum(axis=1)
        self.data = self.data.loc[:, ["others", target,  "y"]] 
        
        self.features = ["others", target]
        
        mask1 = (self.data[target] == 1) | (self.data["others"] == 1)
        mask2 = (self.data[target] == 1) & (self.data["others"] == 1)
        
        self.data = self.data[mask1 & ~mask2]
        
        if "train" in self.data_path.lower():
            num_targets = self.data[target].sum().item()
            num_others = self.data["others"].sum().item()
            
            with open("training_metadata/data_num.json", 'w') as f:
                json.dump({"num_targets": num_targets, "num_others": num_others}, f)
            
            print(f"num_targets: {num_targets}, num_others: {num_others}.")
           
    def __getitem__(self, idx):
        def img_shape_fix(targ):
            # Backward compatibility: some saved rows keep y as [tensor].
            if isinstance(targ, list):
                if len(targ) == 0:
                    raise ValueError("Empty list in y column; expected image tensor")
                targ = targ[0]

            if not isinstance(targ, torch.Tensor):
                targ = torch.tensor(np.array(to_pil(targ)), dtype=torch.float32)

            img_shape = targ.shape
            
            if img_shape[0] == 4:
                targ = targ[:3, :, :]
            elif len(img_shape) == 2 or img_shape[0] < 3:
                targ = to_pil(targ)
                targ = torch.tensor(np.array(targ.convert("RGB")), dtype=torch.float32).permute(2, 0, 1)
            return targ
        
        if self.pipeline_type == "IMAGE_GEN":
            pass # пока что оставим, так как не совсем понятно, как будет устроен пайплайн для генерации изображений
            
        elif self.pipeline_type == "IMAGE_CLASS":
            y_data = self.data[self.features].iloc[idx].values # [0, 1] - targets
            X_data = self.data["y"].iloc[idx] # img - features
                    
            X_data = img_shape_fix(X_data)
            
            X_data = torch.tensor(X_data, dtype=torch.float32) 
            y_data = torch.tensor(y_data.argmax(axis=0), dtype=torch.float32)   
                                
        return X_data, y_data
            
    def __len__(self):
        return len(self.data)

class DatasetSettings():
    def __init__(self, features: list, target_class: str, pipeline_type: str, id: int):
        self.features = features
        self.target_class = target_class
        self.pipeline_type = pipeline_type
        self.dataset_id = id

    def setup(self):
        train_dataset = SLesionDataset(
            data_path=f"compressed/{self.dataset_id}__merged_train.pt",
            features=self.features,
            target_class=self.target_class,
            pipeline_type=self.pipeline_type
        )

        test_dataset = SLesionDataset(
            data_path=f"compressed/{self.dataset_id}__merged_test.pt",
            features=self.features,
            target_class=self.target_class,
            pipeline_type=self.pipeline_type
        )
        
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
        
        print("Finished preparing datasets. Saving to compressed/datasets.pt...")
        
        torch.save(
            {
                "train": train_dataset,
                "val": val_dataset,
                "test": test_dataset
            },
            f"compressed/{self.dataset_id}__datasets.pt"
        )
        
        print("Datasets saved successfully.")
        
            
        