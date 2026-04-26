from imports import *
from training_metadata.config import StaticCFG, num_targets, num_others
from airflow_utils.func import to_pil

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
        
        mask1 = (self.data[target] == 1) | (self.data["others"] == 1)
        mask2 = (self.data[target] == 1) & (self.data["others"] == 1)
        
        self.data = self.data[mask1 & ~mask2]
        
        if "train" in self.data_path.lower():
            global num_targets, num_others
            
            num_targets = self.data[target].sum().item()
            num_others = self.data["others"].sum().item()
            
            print(f"num_targets: {num_targets}, num_others: {num_others}.")
           
    def __getitem__(self, idx):
        def img_shape_fix(targ):
            img_shape = targ.shape
            
            if img_shape[0] == 4:
                targ = targ[:3, :, :]
            elif len(img_shape) == 2 or img_shape[0] < 3:
                targ = to_pil(targ)
                targ = torch.tensor(np.array(targ.convert("RGB")))
            return targ
        
        if self.pipeline_type == "IMAGE_GEN":
            y_data = self.data[self.target].iloc[idx]
            X_data = self.data.drop(columns=self.target).iloc[idx]
                        
            y_data = img_shape_fix(y_data)
            
            X_data = torch.tensor(X_data, dtype=torch.float32) 
            y_data = torch.tensor(y_data, dtype=torch.float32)
            
        elif self.pipeline_type == "IMAGE_CLASS":
            X_data = self.data[self.features].iloc[idx] # y
            y_data = self.data.drop(columns=self.features).iloc[idx] # [0, 1]
            
            X_data = img_shape_fix(X_data)
            
            X_data = torch.tensor(X_data, dtype=torch.float32) 
            y_data = torch.tensor(y_data.values.argmax(axis=0), dtype=torch.float32)   
                                
        return X_data, y_data
            
    def __len__(self):
        return len(self.data)
    
def collate_fn(batch):
    X_data, y_data = zip(*batch)
    
    X_data = torch.stack(X_data)
    y_data = torch.stack(y_data)
    
    return X_data, y_data

class DatasetSettings():
    def __init__(self, features: list, target_class: str, pipeline_type: str):
        self.features = features
        self.target_class = target_class
        self.pipeline_type = pipeline_type

    def setup(self):
        train_dataset = SLesionDataset(
            data_path="compressed/merged_train.pt",
            features=self.features,
            target_class=self.target_class,
            pipeline_type=self.pipeline_type
        )

        test_dataset = SLesionDataset(
            data_path="compressed/merged_test.pt",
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
            f"compressed/datasets.pt"
        )
        
        print("Datasets saved successfully.")
        
            
        