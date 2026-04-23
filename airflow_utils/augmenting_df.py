import os
import numpy as np
import pandas as pd
import torch
from airflow_utils.func import augment, to_pil
import matplotlib.pyplot as plt 
import seaborn as sns
import ast

class Augmentor():
    def __init__(self):
        self.DATASETS_PATH = os.path.join(os.getcwd(), "compressed")
        self.CLASSES = ["dx_akiec", "dx_bcc", "dx_mel", "dx_scc", "dx_sk", "dx_pbk", "dx_nv", "dx_vasc", "dx_df", "dx_bkl"]
        self.classes_to_aug = []
        self.df_dict = {"merged_train": None, "merged_test": None, "merged_val": None}
        
        self.thresholds = None
        
        self.augmented_data = pd.DataFrame()
            
    def __load_datasets(self):
        data = os.listdir(self.DATASETS_PATH)
        
        if not data:
            raise ValueError("No merged datasets found in compressed/. Please run the merging DAG first.")
        else:
            for dataset in data:
                dataset_path = os.path.join(self.DATASETS_PATH, dataset)
                
                if dataset.startswith("merged_train"):
                    self.df_dict["merged_train"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("merged_test"):
                    self.df_dict["merged_test"] = (torch.load(dataset_path, weights_only=False), dataset_path)
                elif dataset.startswith("merged_val"):
                    self.df_dict["merged_val"] = (torch.load(dataset_path, weights_only=False), dataset_path)
        
        print("Merged datasets loaded successfully. Preparing to augment...")
    
    def __set_augment_rule(self, thresholds: dict):
        """Устанавливает правила аугментации на основе текущего распределения классов в merged_train. Указываем долю прироста для целевых классов."""
        
        if self.classes_to_aug == []:
            self.thresholds = thresholds
            [self.classes_to_aug.append(key) for key in thresholds.keys()] 
        else:
            self.thresholds = {key:value for key, value in zip(self.classes_to_aug, thresholds.values())}
        
        print(f"Augmentation rules set: \n{self.thresholds}")
            
    def __plot_distr(self, data):
        OUTPUT_DIR = os.path.join(os.getcwd(), "tmp", "merged")        
        fig, axes = plt.subplots(1, 1, figsize=(15, 10))
        
        ref_columns = list(set(self.CLASSES).intersection(set(self.df_dict["merged_train"][0].columns)))
        
        orig_counts = self.df_dict["merged_train"][0][ref_columns].sum()
        aug_sums = data[ref_columns].sum()
        
        print("\n\n")
        print(f"Original sums:\n{orig_counts}")
        print("\n\n")
        print(f"Augmented sums:\n{aug_sums}")

        aug_counts =  orig_counts + data[ref_columns].sum()
        
        orig_counts = orig_counts.sort_values(ascending=True)
        aug_counts = aug_counts.sort_values(ascending=True)
        
        ax1 = sns.barplot(data=orig_counts, ax=axes, label="Original", color="#8897EC", zorder=2)
        ax2 = sns.barplot(data=aug_counts, ax=axes, label="Augmented", color="#FDCE86", zorder=1)
        
        for container in ax1.containers:
            ax1.bar_label(container)
        
        for container in ax2.containers:
            ax2.bar_label(container)
        
        plt.legend()
        plt.title("Class Distribution Before and After Augmentation")
        plt.savefig(os.path.join(OUTPUT_DIR, "augmented_distribution.png"))
        plt.close()
    
    def run(self, cycles: int, plot_distr: bool, thresholds: dict, rare_classes: list = None):        
        cycles = int(cycles)
        thresholds = ast.literal_eval(thresholds)
        self.classes_to_aug = rare_classes 
        
        self.__load_datasets()
        self.__set_augment_rule(thresholds)
        
        print(f"Starting augmentation. Size of original train set: {len(self.df_dict['merged_train'][0])} samples.")
        
        def sample_data(class_name, target_proportion):
            targ_class_num = self.df_dict["merged_train"][0].loc[:, class_name].value_counts().loc[1] # количество образцов целевого класса в исходном датасете
                        
            sampler_result = (lambda x, x_p: 
                self.df_dict["merged_train"][0] # берем исходный датасет
                .loc[self.df_dict["merged_train"][0][x] == 1, x] # фильтруем по целевому классу, где тот присутствует 
                .sample(n=round(targ_class_num * x_p), replace=True) # сэмплируем с повторениями до достижения целевой пропорции
                .index # возвращаем индексы отобранных образцов
                )(class_name, target_proportion)
            
            return sampler_result
        
        def augment_samples(sampled_indices):
            orig_sample = self.df_dict["merged_train"][0].loc[sampled_indices]
            
            X_data = orig_sample.drop(columns="y")
            y_data = orig_sample["y"]
            
            y_augmented = y_data.apply(lambda x: augment(to_pil(x)))
            
            X_data["y"] = y_augmented
            
            return X_data
            
        for i in range(cycles):
            dx_cls1_idx = sample_data(self.classes_to_aug[0], self.thresholds[self.classes_to_aug[0]])
            dx_cls2_idx = sample_data(self.classes_to_aug[1], self.thresholds[self.classes_to_aug[1]])
            dx_cls3_idx = sample_data(self.classes_to_aug[2], self.thresholds[self.classes_to_aug[2]])
            
            total_extended = np.concatenate([dx_cls1_idx, dx_cls2_idx, dx_cls3_idx])
            
            self.augmented_data = pd.concat([self.augmented_data, augment_samples(total_extended)], axis=0, ignore_index=True)
            
            print(f"Aug cycle {i+1}/{cycles} - new {len(total_extended)} samples...")
        
        old_size = os.path.getsize(self.df_dict["merged_train"][1]) / (1024 * 1024)
        print(f"Before augmentation - train samples: {len(self.df_dict['merged_train'][0])}. Old train size: {old_size:.2f} MB.")
        
        torch.save(pd.concat([self.df_dict["merged_train"][0], self.augmented_data], axis=0, ignore_index=True), os.path.join(self.DATASETS_PATH, "merged_train.pt"))
        new_size = os.path.getsize(os.path.join(self.DATASETS_PATH, "merged_train.pt")) / (1024 * 1024)
        
        print(f"Augmentation completed. Total train samples: {len(self.df_dict['merged_train'][0]) + len(self.augmented_data)}. New train size: {new_size:.2f} MB.")
        
        self.__plot_distr(self.augmented_data) if plot_distr else ...
        
        
        
        
        
        
        
        