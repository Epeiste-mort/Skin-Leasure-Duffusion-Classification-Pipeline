from dotenv import load_dotenv
load_dotenv()

import os
import pandas as pd
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from pathlib import Path
import seaborn as sns

class ISIC():
    def __init__(self):
        TEST_IMG = os.environ.get("ISIC_TEST_IMG")
        TRAIN_IMG = os.environ.get("ISIC_TRAIN_IMG")
        self.COMPRESSED_DIR = os.path.join(os.getcwd(), "compressed")
        self.FOLDERS = ["actinic keratosis", "basal cell carcinoma", "dermatofibroma", "squamous cell carcinoma",
           "melanoma", "nevus", "pigmented benign keratosis", "seborrheic keratosis", "vascular lesion"]

        self.FOLDER_TO_CLASS = {
            "actinic keratosis": "akiec",
            "basal cell carcinoma": "bcc",
            "pigmented benign keratosis": "pbk", # добавленный класс
            "seborrheic keratosis": "sk", # добавленный класс
            "dermatofibroma": "df",
            "melanoma": "mel",
            "nevus": "nv",
            "vascular lesion": "vasc",
            "squamous cell carcinoma": "scc"  # добавленный класс
        }

        self.train_df = None
        self.test_df = None 
        
        self.DATA_VOCAB_TRAIN = {f:list(map(lambda x: TRAIN_IMG + "/" + f"{f}/" + x, os.listdir(TRAIN_IMG + f"/{self.FOLDERS[num]}"))) for num, f in enumerate(self.FOLDERS)}
        self.DATA_VOCAB_TEST = {f:list(map(lambda x: TEST_IMG + "/" + f"{f}/" + x, os.listdir(TEST_IMG + f"/{self.FOLDERS[num]}"))) for num, f in enumerate(self.FOLDERS)}

        self.MAX_VALUE = len(max(max(self.DATA_VOCAB_TRAIN.values(), key=lambda x: len(x)), max(self.DATA_VOCAB_TEST.values(), key=lambda x: len(x))))

        self.if_augment = False
        self.if_plot = False

    def run(self, df_size: int, plot_distr: bool = False, augment_data: bool = False):
        df_size = int(df_size)

        if plot_distr:
            self.if_plot = True
            
        if augment_data:
            self.if_augment = True

        return self.__preproc(df_size)
    
    def __plot_distr(self, data, idx_aug = None, filename: str = "isic_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "tmp", "isic_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        plot_data1 = data["dx"].value_counts().reset_index(name='count')
        ax1 = sns.barplot(data=plot_data1, x="dx", y="count", label="Original", ax=axes, zorder=2)
        
        if idx_aug is not None:
            plot_data2 = pd.concat([data, data.loc[idx_aug]]) # и объединяем с расширенным
            plot_data2 = plot_data2["dx"].value_counts().reset_index(name='count') 

            ax2 = sns.barplot(data=plot_data2, x="dx", y="count", label="Augmented", ax=axes, zorder=1)

            for container in ax2.containers:
                ax2.bar_label(container)
        else:
            for container in ax1.containers:
                ax1.bar_label(container)
        
        plt.tight_layout()
        plt.legend(title="Обозначения", fontsize=10)
        fig.savefig(os.path.join(OUTPUT_DIR, filename))
        plt.close(fig)

        print(f"Plot saved in {os.path.join(OUTPUT_DIR, filename)}.")

    def __preproc(self, df_size: int):
        test_df, train_df = self.__splitting()

        for key, value in self.DATA_VOCAB_TRAIN.items():
            train_df.loc[:len(value)-1, key] = value
        
        for key, value in self.DATA_VOCAB_TEST.items():
            test_df.loc[:len(value)-1, key] = value

        train_df = train_df.rename(columns=self.FOLDER_TO_CLASS)
        test_df = test_df.rename(columns=self.FOLDER_TO_CLASS)

        # переходим к long-формату 
        train_df = train_df.melt(var_name="label", value_name="image_path").dropna()
        test_df = test_df.melt(var_name="label", value_name="image_path").dropna()

        test_df.rename(columns={"image_path":"y", "label":"dx"}, inplace=True)
        train_df.rename(columns={"image_path":"y", "label":"dx"}, inplace=True)
        
        if df_size != len(train_df) + len(test_df) and df_size > 0 and df_size < len(train_df) + len(test_df):
            test_df, train_df = self.__splitting(train_df=train_df, test_df=test_df, 
                                                df_size=df_size, data_cut=True)

        self.train_df = train_df
        self.test_df = test_df

        test_df["y"] = test_df["y"].apply(lambda x: transform(Image.open(x)))
        train_df["y"] = train_df["y"].apply(lambda x: transform(Image.open(x)))

        aug_df, idx_aug = ISIC.__augment(train_df) if self.if_augment else (pd.DataFrame(), None)

        self.__plot_distr(
            data=self.train_df,
            filename="isic_train_distribution.png",
            idx_aug = idx_aug if self.if_augment else None
        ) if self.if_plot == True else ...
        
        self.__plot_distr(
            data=self.test_df,
            filename="isic_test_distribution.png",
        ) if self.if_plot == True else ...
        
        test_df = pd.get_dummies(test_df, columns=["dx"], dtype=int)
        train_df = pd.get_dummies(train_df, columns=["dx"], dtype=int)
        aug_df = pd.get_dummies(aug_df, columns=["dx"], dtype=int)
        
        train_df = pd.concat([aug_df, train_df])
        train_df.fillna(0, inplace=True) # заполняем нулями пропуски в новых признаках после one-hot-encoding (после аугментации была выборка только по 4 классам, а не по всем 9)

        self.__save_data(train_df, test_df)

        print("Preprocessing ISIC finished succesfully...")

    def __save_data(self, train_df, test_df):
        torch.save(train_df, self.COMPRESSED_DIR + r"/isic_train.pt")
        torch.save(test_df, self.COMPRESSED_DIR + r"/isic_test.pt")
        
        print(f"ISIC train set size: {len(train_df)}, ISIC test set size: {len(test_df)} saved in compressed/.")

    def __splitting(self, train_df: pd.DataFrame = None, test_df: pd.DataFrame = None, df_size = None, data_cut: bool = False):
        from sklearn.model_selection import train_test_split

        if data_cut:
            merged_df = pd.concat([train_df, test_df])

            reduced_df, _ = train_test_split(
                merged_df,
                test_size=len(merged_df) - df_size,
                stratify=merged_df["dx"], # стратифицируем
                random_state=42
            )

            train_df, test_df = train_test_split(
                reduced_df,
                test_size=0.2,
                stratify=reduced_df["dx"], # стратифицируем
                random_state=42
            )
        else:
            test_df, train_df = pd.DataFrame(
                index=range(self.MAX_VALUE), columns=self.FOLDERS), pd.DataFrame(index=range(self.MAX_VALUE), 
                columns=self.FOLDERS
            )

        return test_df, train_df

    @staticmethod
    def __augment(df_proc: pd.DataFrame):
        np.random.seed(54)

        sampler_adv = lambda class_name, target_num: df_proc[df_proc["dx"] == class_name].sample(n=np.abs(target_num - df_proc["dx"].value_counts().loc[class_name]), replace=True).index

        scc_val = (np.abs(df_proc["dx"].value_counts().loc["nv"] - (df_proc["dx"].value_counts().loc["nv"] % 10))).T

        scc_extended = sampler_adv("scc", scc_val)
        akiec_extended = sampler_adv("akiec", np.random.randint(round(scc_val // 2)))
        vasc_extended = sampler_adv("vasc", scc_val)
        df_extended = sampler_adv("df", np.random.randint(round(scc_val // 2)))

        total_extended = np.concatenate([scc_extended, akiec_extended, vasc_extended, df_extended])
        
        extra_targ = df_proc.loc[total_extended].copy().reset_index(drop=True) # исключаем случаи записи Series вместо единичных tensor-объектов (проблема дублирования)
        extra_targ["y"] = extra_targ["y"].apply(lambda x: augment(to_pil(x)))

        return extra_targ, total_extended
