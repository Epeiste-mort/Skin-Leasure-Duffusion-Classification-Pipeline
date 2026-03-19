import os
import pandas as pd
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import numpy as np
import matplotlib.pyplot as plt

class ISIC():
    def __init__(self):
        TEST_IMG = r"datasets\ISIC\Skin cancer ISIC The International Skin Imaging Collaboration\Test"
        TRAIN_IMG = r"datasets\ISIC\Skin cancer ISIC The International Skin Imaging Collaboration\Train"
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

        self.DATA_VOCAB_TRAIN = {f:list(map(lambda x: TRAIN_IMG + "\\" + f"{f}\\" + x, os.listdir(TRAIN_IMG + f"\\{self.FOLDERS[num]}"))) for num, f in enumerate(self.FOLDERS)}
        self.DATA_VOCAB_TEST = {f:list(map(lambda x: TEST_IMG + "\\" + f"{f}\\" + x, os.listdir(TEST_IMG + f"\\{self.FOLDERS[num]}"))) for num, f in enumerate(self.FOLDERS)}

        self.MAX_VALUE = len(max(max(self.DATA_VOCAB_TRAIN.values(), key=lambda x: len(x)), max(self.DATA_VOCAB_TEST.values(), key=lambda x: len(x))))

        self.if_plot = False

    def run(self, df_size: int, plot_distr: bool = False):
        if plot_distr:
            self.if_plot = True
        else:
            pass

        return self.__preproc(df_size, plot_distr)
    
    @staticmethod
    def __plot_distr(train_df, test_df, size, if_augmented: bool = False):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        train_df['dx'].value_counts().plot(kind='bar', ax=axes[0], color='skyblue')
        axes[0].set_title(f'Распределение классов в датасете ISIC до аугментации (sample={len(train_df)})') if if_augmented == False else axes[0].set_title(f'Распределение классов в датасете ISIC после аугментации (sample={len(train_df)})')

        test_df['dx'].value_counts().plot(kind='bar', ax=axes[1], color='lightcoral')
        axes[1].set_title(f'Распределение классов в датасете ISIC до аугментации (sample={len(test_df)})') if if_augmented == False else axes[1].set_title(f'Распределение классов в датасете ISIC после аугментации (sample={len(test_df)})')

        for ax in axes:
            for c in ax.containers:
                ax.bar_label(c, fmt='%d', padding=3)

        plt.tight_layout()

        if if_augmented:
            plt.savefig(f"aug-isic_plot{size}.png")
        else:
            plt.savefig(f"orig-isic_plot{size}.png")

    def __preproc(self, df_size: int, plot_distr: bool = False):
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

        if self.if_plot:
            ISIC.__plot_distr(
                train_df=train_df,
                test_df=test_df,
                size=df_size
            )
        else:
            pass

        test_df["y"] = test_df["y"].apply(lambda x: transform(Image.open(x)))
        train_df["y"] = train_df["y"].apply(lambda x: transform(Image.open(x)))

        aug_df = ISIC.__augment(train_df)

        if self.if_plot:
            ISIC.__plot_distr(
                train_df=pd.concat([aug_df, train_df]),
                test_df=test_df,
                size=df_size,
                if_augmented = True
            )
        else:
            pass

        test_df = pd.get_dummies(test_df, columns=["dx"], dtype=int)
        train_df = pd.get_dummies(train_df, columns=["dx"], dtype=int)
        aug_df = pd.get_dummies(aug_df, columns=["dx"], dtype=int)

        train_df = pd.concat([aug_df, train_df])

        print("Preprocessing finished succesfully...")

        return train_df, test_df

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

        sampler_adv = lambda class_name, target_num: df_proc[df_proc["dx"] == class_name].sample(n=(target_num - df_proc["dx"].value_counts().loc[class_name]), replace=True).index

        scc_val = (np.abs(df_proc["dx"].value_counts().loc["nv"] - (df_proc["dx"].value_counts().loc["nv"] % 10))).T

        scc_extended = sampler_adv("scc", scc_val)
        akiec_extended = sampler_adv("akiec", np.random.randint(low=round(scc_val // 2.5), high=round(scc_val // 2)))
        vasc_extended = sampler_adv("vasc", scc_val)
        df_extended = sampler_adv("df", np.random.randint(low=round(scc_val // 2.5), high=round(scc_val // 2)))

        total_extended = np.concatenate([scc_extended, akiec_extended, vasc_extended, df_extended])
        
        extra_targ = df_proc.loc[total_extended].copy().reset_index(drop=True) # исключаем случаи записи Series вместо единичных tensor-объектов (проблема дублирования)
        extra_targ["y"] = extra_targ["y"].apply(lambda x: augment(to_pil(x)))

        return extra_targ
