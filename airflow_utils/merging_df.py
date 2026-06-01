from imports import *

class Merger():
    def __init__(self):
        self.DATASETS_PATH = os.path.join(os.getcwd(), "compressed")
        self.CLASSES = ["dx_akiec", "dx_bcc", "dx_mel", "dx_scc", "dx_sk", "dx_pbk", "dx_nv", "dx_vasc", "dx_df", "dx_bkl"]
        self.df_dict = {"isic_train": None, "isic_test": None, "ham_train": None, "ham_test": None, "pad_train": None, "pad_test": None}

        self.ref_columns = None
        
    def __load_datasets(self):
        data = os.listdir(self.DATASETS_PATH)
        
        if not data:
            raise ValueError("No preprocessed datasets found in compressed/. Please run the preprocessing DAG first.")
        else:
            for dataset in data:
                dataset_path = os.path.join(self.DATASETS_PATH, dataset)
                
                if dataset.startswith("isic_train"):
                    self.df_dict["isic_train"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("isic_test"):
                    self.df_dict["isic_test"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("ham_train"):
                    self.df_dict["ham_train"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("ham_test"):
                    self.df_dict["ham_test"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("pad_train"):
                    self.df_dict["pad_train"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("pad_test"):
                    self.df_dict["pad_test"] = (torch.load(dataset_path, weights_only=False), dataset_path)
        
        print("Datasets loaded successfully. Preparing to preprocess...")
    
    def __converting_objects(self, test, train):
        test_X = test.drop(columns=["y"]).copy()
        train_X = train.drop(columns=["y"]).copy()

        # Приводим только bool-колонки к int, чтобы не ломаться на NaN в числовых признаках.
        for df in (test_X, train_X):
            bool_cols = df.select_dtypes(include=["bool"]).columns
            if len(bool_cols) > 0:
                df[bool_cols] = df[bool_cols].astype(int)
    
        return test_X, train_X 
    
    def __merge_datasets(self, test_data: list, train_data: list) -> tuple:
        merged_test = pd.concat(test_data, axis=0)
        merged_train = pd.concat(train_data, axis=0)
        
        if "age" in merged_test.columns:
            merged_test["age"] = merged_test["age"].fillna(merged_test["age"].median())
        if "age" in merged_train.columns:   
            merged_train["age"] = merged_train["age"].fillna(merged_train["age"].median())
        
        merged_train.fillna(0, inplace=True)
        merged_test.fillna(0, inplace=True)
        
        return merged_test, merged_train  

    def __plot_distr(self, size, train_data, test_data, prefix: str = "train_test"):
        OUTPUT_DIR = os.path.join(os.getcwd(), "plots", "merged")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        train_data = train_data[list(self.ref_columns)]
        test_data = test_data[list(self.ref_columns)]

        train_data = train_data.sum()
        test_data = test_data.sum()
        
        ax0 = train_data.sort_values().plot(kind='bar', ax=axes[0], title='Train Data Distribution')
        ax1 = test_data.sort_values().plot(kind='bar', ax=axes[1], title=f'{prefix.split("_")[1].capitalize()} Data Distribution')
        
        for container in ax0.containers:
            ax0.bar_label(container) 
            
        for container in ax1.containers:
            ax1.bar_label(container) 

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{size}.{prefix}__distribution.png"))
        plt.close()
        
        return train_data.sort_values().iloc[:3]
    
    def __delete(self):
        for dataset_meta in self.df_dict.values():
            if dataset_meta is None:
                continue
            try:
                os.remove(dataset_meta[1])
                print(f"Dataset {dataset_meta[1]} deleted successfully...")
            except Exception as e:
                print(f"Dataset {dataset_meta[1]} not found or already deleted. Skipping... Error: {e}")
                continue

    def run(self):
        self.__load_datasets()
    
        test_tmp = []
        train_tmp = []
        
        if self.df_dict["isic_test"] is not None and self.df_dict["isic_train"] is not None:
            isic_test_X, isic_train_X = self.__converting_objects(self.df_dict["isic_test"][0], self.df_dict["isic_train"][0]) 
            
            isic_test_X["y"] = self.df_dict["isic_test"][0]["y"]
            isic_train_X["y"] = self.df_dict["isic_train"][0]["y"]
            
            test_tmp.append(isic_test_X)
            train_tmp.append(isic_train_X)
        
        if self.df_dict["ham_test"] is not None and self.df_dict["ham_train"] is not None:
            ham_test_X, ham_train_X = self.__converting_objects(self.df_dict["ham_test"][0], self.df_dict["ham_train"][0])
        
            ham_test_X["y"] = self.df_dict["ham_test"][0]["y"]
            ham_train_X["y"] = self.df_dict["ham_train"][0]["y"]

            test_tmp.append(ham_test_X)
            train_tmp.append(ham_train_X)
        
        if self.df_dict["pad_test"] is not None and self.df_dict["pad_train"] is not None:
            pad_test_X, pad_train_X = self.__converting_objects(self.df_dict["pad_test"][0], self.df_dict["pad_train"][0])
            
            pad_test_X = pad_test_X.T.groupby(level=0).max().T
            pad_train_X = pad_train_X.T.groupby(level=0).max().T
            
            pad_test_X["y"] = self.df_dict["pad_test"][0]["y"]
            pad_train_X["y"] = self.df_dict["pad_train"][0]["y"]

            test_tmp.append(pad_test_X)
            train_tmp.append(pad_train_X)
        
        print("Datasets preprocessed successfully. Preparing to merge...")
        
        merged_test, merged_train = self.__merge_datasets([*test_tmp], [*train_tmp])
        
        self.ref_columns = list(set(self.CLASSES).intersection(set(merged_train.columns)))
        
        train_size = int(0.8 * len(merged_train))
        val_size = len(merged_train) - train_size
        overall_size = len(merged_train) + len(merged_test)
        
        stratify_labels = merged_train[self.ref_columns].idxmax(axis=1)
        merged_train, merged_val = train_test_split(merged_train, test_size=val_size, random_state=42, stratify=stratify_labels)
        
        rare_classes = self.__plot_distr(overall_size, merged_train, merged_test)
        self.__plot_distr(overall_size, merged_train, merged_val, "train_val")
        
        print(f"Top 3 rare classes detected: \n{rare_classes}", end="\n")
        
        torch.save(merged_test, os.path.join(self.DATASETS_PATH, f"{overall_size}__merged_test.pt"))
        torch.save(merged_train, os.path.join(self.DATASETS_PATH, f"{overall_size}__merged_train.pt"))  
        torch.save(merged_val, os.path.join(self.DATASETS_PATH, f"{overall_size}__merged_val.pt"))
        
        print(f"Merged train set size: {len(merged_train)}; Merged test set size: {len(merged_test)}; Merged val set size: {len(merged_val)} saved in compressed/.")
        
        self.__delete() # пока что пусть будет private 
        
        return {"rare_classes": rare_classes.index.tolist(), "overall_size": overall_size}