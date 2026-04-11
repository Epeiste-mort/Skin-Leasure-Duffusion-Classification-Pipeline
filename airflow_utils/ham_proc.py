from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import seaborn as sns

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from pathlib import Path

class HAM():
    def __init__(self):
        DATASET_PATH = os.environ.get("HAM_DATASET_PATH")
        IMAGES_DIR1 = os.environ.get("HAM_IMAGES_DIR1")
        IMAGES_DIR2 = os.environ.get("HAM_IMAGES_DIR2")
        self.COMPRESSED_DIR = os.path.join(os.getcwd(), "compressed")

        self.target_dir1 = lambda x: os.path.join(IMAGES_DIR1, x + ".jpg")
        self.target_dir2 = lambda x: os.path.join(IMAGES_DIR2, x + ".jpg")
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "HAM10000_metadata.csv"))

        self.if_augment = False
        self.if_plot = False
    
    def run(self, df_size: int, plot_distr: bool = False, augment_data: bool = False):
        df_size = int(df_size)
        
        if len(self.metadata) < df_size or df_size < 500:
            raise ValueError(f"df_size must be between 500 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("dx_type", group_keys=False)
                .apply(lambda x: x.sample(frac=df_size/len(self.metadata), random_state=42))
            )
            
        if augment_data:
            self.if_augment = True
        
        if plot_distr:
            self.if_plot = True
        
        return self.__preproc()

    def __plot_distr(self, data = None, index_to_del = None, idx_aug = None, filename: str = "ham_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "tmp", "ham_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        if data is None:
            data_idx = self.metadata.index # получаем индекс для df_encoded
            data = self.metadata["dx"].value_counts().reset_index() # посмотрим на количество представленных классов 

            ax1 = sns.barplot(data=data, x="dx", y="count", label="Original", ax=axes, zorder=2)

        else:
            data_idx = data.index
            data=data["dx"].value_counts().reset_index()
            
            ax1 = sns.barplot(data=data, x="dx", y="count", label="Original", ax=axes, zorder=2)
            
        dx_data = self.metadata["dx"].drop(index=index_to_del) # получаем вначале для df_encoded
        dx_data = pd.concat([dx_data, dx_data.loc[idx_aug]]) if idx_aug is not None else dx_data # и объединяем с расширенным

        dx_data = dx_data.loc[data_idx]
        plot_data = dx_data.value_counts().rename_axis('dx').reset_index(name='count')

        ax2 = sns.barplot(data=plot_data, x="dx", y="count", label="Augmented", ax=axes, zorder=1)

        for container in ax2.containers:
            ax2.bar_label(container)       
        
        plt.tight_layout()
        plt.legend(title="Обозначения", fontsize=10)
        fig.savefig(os.path.join(OUTPUT_DIR, filename))
        plt.close(fig)

        print(f"Plot saved in {os.path.join(OUTPUT_DIR, filename)}.")

    def __preproc(self):
        # удаляем каждый второй элемент из класса "nv"
        index_to_del = self.metadata[self.metadata["dx"] == "nv"].iloc[::2].index 
        df_proc = self.metadata.drop(index=index_to_del) # удаляем отобранные элементы
        location_img = self.metadata["image_id"].drop(index=index_to_del)
        
        aug_indexes = HAM.__augment(df_proc) if self.if_augment else None

        # удаляем ненужные колонки
        preproc_df = df_proc.drop(columns=["lesion_id", "image_id"])
        # делаем one-hot
        df_encoded = pd.get_dummies(preproc_df, columns=["dx", "localization", "sex"], dtype=int) 

        targ_df = location_img.apply(
            lambda x: transform(Image.open(self.target_dir1(x))) 
            if os.path.exists(self.target_dir1(x)) else None
        )

        nan_found = targ_df[targ_df.isna() == True].index # маска для поиска пропущенных значений
        targ_df[nan_found] = location_img.loc[nan_found].apply(lambda x: transform(Image.open(self.target_dir2(x)))) # помещаем найденные изображения в соответствующие позиции None

        df_encoded["y"] = targ_df
        
        aug_df = HAM.__augment(df_proc=df_encoded, targ_df=targ_df, idx_aug=aug_indexes) if self.if_augment else pd.DataFrame()

        final_df = pd.concat([df_encoded, aug_df])

        print(f"aug_indexes: {aug_indexes}")

        train_df, test_df = self.__splitting(
            idx_aug=aug_indexes,
            idx_delete=index_to_del,
            final_df=final_df
        )

        self.__plot_distr(
            data=self.metadata.loc[train_df.index],
            filename="ham_train_distribution.png",
            index_to_del = index_to_del,
            idx_aug = aug_indexes
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=self.metadata.loc[test_df.index],
            filename="ham_test_distribution.png",
            index_to_del = index_to_del,
            idx_aug = aug_indexes
        ) if self.if_plot == True else ...

        self.__save_data(train_df, test_df)
        
        print("Preprocessing HAM finished succesfully...")
        
    def __save_data(self, train_df, test_df):
        torch.save(train_df, self.COMPRESSED_DIR + r"/ham_train.pt")
        torch.save(test_df, self.COMPRESSED_DIR + r"/ham_test.pt")
        
        print(f"HAM train set size: {len(train_df)}, HAM test set size: {len(test_df)} saved in compressed/.")
    
    def __splitting(self, idx_aug, idx_delete, final_df: pd.DataFrame):
        from sklearn.model_selection import train_test_split
        
        dx_data = self.metadata["dx"].drop(index=idx_delete) # получаем вначале для df_encoded
        dx_data = pd.concat([dx_data, dx_data.loc[idx_aug]]) if idx_aug is not None else dx_data # и объединяем с расширенным 

        train_df, test_df = train_test_split(
            final_df,
            test_size=0.2,
            stratify=dx_data, # стратифицируем
            random_state=42
        )

        return train_df, test_df

    @staticmethod
    def __augment(df_proc: pd.DataFrame, targ_df: pd.DataFrame = None, idx_aug = None):
        np.random.seed(54)

        if targ_df is None:
            sampler = lambda class_name, target_num: df_proc[df_proc["dx"] == class_name].sample(n=np.abs((target_num - df_proc["dx"].value_counts().loc[class_name])), replace=True).index

            akiek_val = (np.abs(df_proc["dx"].value_counts().loc["bcc"] - (df_proc["dx"].value_counts().loc["bcc"] % 10))).T

            akiek_extended = sampler("akiec", akiek_val)
            vasc_extended = sampler("vasc", np.random.randint(round(akiek_val // 2)))
            df_extended = sampler("df", np.random.randint(round(akiek_val // 2)))

            total_extended = np.concatenate([akiek_extended, vasc_extended, df_extended])
            return total_extended
        else:
            extra_targ = targ_df.loc[idx_aug].apply(lambda x: augment(to_pil(x)))
            extra_df = df_proc.loc[idx_aug]
            extra_df["y"] = extra_targ

            return extra_df





