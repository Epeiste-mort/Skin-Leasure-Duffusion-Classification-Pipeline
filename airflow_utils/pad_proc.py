from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib
matplotlib.use("Agg")

import torch
from pathlib import Path

class PAD_UFES():
    def __init__(self):
        DATASET_PATH = os.environ.get("PAD_DATASET_PATH")

        self.RENAME_DICT1 = {
            "gender_MALE": "sex_male",
            "gender_unknown": "sex_unknown",
            "gender_FEMALE": "sex_female",
            "region_ABDOMEN": "localization_abdomen",
            "region_ARM": "localization_upper extremity",
            "region_BACK": "localization_back",
            "region_CHEST": "localization_chest",
            "region_EAR": "localization_ear",
            "region_FACE": "localization_face",
            "region_FOOT": "localization_foot",
            "region_FOREARM": "localization_upper extremity",
            "region_HAND": "localization_hand",
            "region_LIP": "localization_face",
            "region_NECK": "localization_neck",
            "region_NOSE": "localization_face",
            "region_SCALP": "localization_scalp",
            "region_THIGH": "localization_lower extremity",
        }

        self.RENAME_DICT2 = {
            "diagnostic_ACK": "dx_akiec",  # actinic keratosis
            "diagnostic_BCC": "dx_bcc",    # basal cell carcinoma
            "diagnostic_MEL": "dx_mel",    # melanoma
            "diagnostic_NEV": "dx_nv",     # nevus
            "diagnostic_SCC": "dx_scc",    # squamous cell carcinoma
            "diagnostic_SEK": "dx_sk",     # seborrheic keratosis
        }

        self.IMAGES_DIR = os.path.join(os.environ.get("PAD_DATASET_PATH"), "imgs")
        self.COMPRESSED_DIR = os.path.join(os.getcwd(), "compressed")

        self.if_plot = False
        self.augment = False
        
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "metadata.csv"))

    def run(self, df_size: int, plot_distr: bool = False, augment_data: bool = False):
        df_size = int(df_size)
        
        if len(self.metadata) < df_size or df_size < 500:
            raise ValueError(f"df_size must be between 500 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("diagnostic", group_keys=False)
                .sample(frac=df_size/len(self.metadata), random_state=42)
            )
            
        if plot_distr:
            self.if_plot = True
        
        if augment_data:
            self.augment = True

        return self.__preproc()

    def __plot_distr(self, data, idx_aug = None, filename: str = "pad_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "tmp", "pad_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        plot_data1 = data["diagnostic"].value_counts().to_frame("count").reset_index()
        plot_data1.columns = ["diagnostic", "count"]
        ax1 = sns.barplot(data=plot_data1, x="diagnostic", y="count", label="Original", ax=axes, zorder=2)
        
        if idx_aug is not None:
            plot_data2 = pd.concat([data, data.loc[idx_aug]], ignore_index=True) # и объединяем с расширенным
            plot_data2 = plot_data2["diagnostic"].value_counts().to_frame("count").reset_index()
            plot_data2.columns = ["diagnostic", "count"]
            
            ax2 = sns.barplot(data=plot_data2, x="diagnostic", y="count", label="Augmented", ax=axes, zorder=1)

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

    def __preproc(self):
        preproc_df = self.metadata.drop(columns=["lesion_id", "smoke", "drink", "background_father", 
                "background_mother", "pesticide", "skin_cancer_history",
                "cancer_history", "has_piped_water", "has_sewage_system", 
                "fitspatrick", "diameter_1", "diameter_2",
                "itch", "grew", "hurt", "changed", "bleed", "elevation",
                "patient_id", "biopsed"])

        mask = preproc_df["gender"].isna()
        preproc_df.loc[mask, "gender"] = "unknown"
        
        preproc_df_copy = preproc_df.copy()

        preproc_df = pd.get_dummies(preproc_df, columns=["region", "diagnostic", "gender"], dtype=int)

        preproc_df = preproc_df.rename(columns=self.RENAME_DICT1)
        preproc_df = preproc_df.rename(columns=self.RENAME_DICT2)
        preproc_df = preproc_df.rename(columns={"img_id":"y"})

        X_data, y_data = preproc_df.drop(columns=["y"]), preproc_df["y"]

        y_data = y_data.apply(lambda x: os.path.join(self.IMAGES_DIR, x))
        y_data = y_data.apply(lambda x: transform(Image.open(x)))
        
        X_data["y"] = y_data

        train_df, test_df = self.__splitting(
            df=X_data
        )
        
        aug_train_df, _ = self.__augment(y_data=train_df["y"], X_data=train_df.drop(columns=["y"])) if self.augment else (pd.DataFrame(), None)
        aug_test_df, _ = self.__augment(y_data=test_df["y"], X_data=test_df.drop(columns=["y"])) if self.augment else (pd.DataFrame(), None)
        
        train_df_copy = train_df.copy()
        test_df_copy = test_df.copy()
        
        train_df = pd.concat([train_df, aug_train_df])
        test_df = pd.concat([test_df, aug_test_df])

        self.__plot_distr(
            data=preproc_df_copy.loc[train_df_copy.index],
            filename="pad_train_distribution.png",
            idx_aug = aug_train_df.index if self.augment else None
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=preproc_df_copy.loc[test_df_copy.index],
            filename="pad_test_distribution.png",
            idx_aug = aug_test_df.index if self.augment else None
        ) if self.if_plot == True else ...

        self.__save_data(train_df, test_df)
        
        print("Preprocessing PAD-UFES-20 finished succesfully...")
      
    def __save_data(self, train_df, test_df):
        torch.save(train_df, self.COMPRESSED_DIR + r"/pad_train.pt")
        torch.save(test_df, self.COMPRESSED_DIR + r"/pad_test.pt")
        
        print(f"PAD-UFES-20 train set size: {len(train_df)}, PAD-UFES-20 test set size: {len(test_df)} saved in compressed/.")
        
    def __splitting(self, df: pd.DataFrame):
        dx_cols = [c for c in df.columns if c.startswith("dx_")]
        stratify_labels = df[dx_cols].idxmax(axis=1).str.removeprefix("dx_")
        
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            stratify=stratify_labels, # стратифицируем
            random_state=42
        )

        return train_df, test_df

    def __augment(self, y_data: pd.DataFrame, X_data: pd.DataFrame):
        np.random.seed(54)
        
        data_to_sample_from = self.metadata.loc[X_data.index, "diagnostic"]
        
        def sampler_adv(class_name, target_num):
            mask = data_to_sample_from == class_name
            indices = mask[mask].index.to_numpy()
            current_count = len(indices)
            n_to_sample = abs(int(target_num) - current_count)
            
            if n_to_sample == 0:
                return np.array([], dtype=int)
            return np.random.choice(indices, size=n_to_sample, replace=True)
        
        # sampler_adv = (
        #     lambda class_name, target_num: data_to_sample_from[data_to_sample_from == class_name]
        #     .sample(
        #         n=(abs(target_num - data_to_sample_from.value_counts().loc[class_name])), 
        #         replace=True
        #         ).index)

        scc_val = (np.abs(data_to_sample_from.value_counts().loc["NEV"] - (data_to_sample_from.value_counts().loc["NEV"] % 10))).T        

        scc_extended = sampler_adv("SCC", np.random.randint(round(scc_val // 2)))
        mv_extended = sampler_adv("NEV", np.random.randint(round(scc_val // 2)))
        bkl_extended = sampler_adv("SEK", np.random.randint(round(scc_val // 2)))
        mel_extended = sampler_adv("MEL", scc_val)

        total_extended = np.concatenate([scc_extended, mv_extended, bkl_extended, mel_extended])
        
        extra_targ = y_data.loc[total_extended]
        extra_targ = extra_targ.apply(lambda x: augment(to_pil(x)))

        extra_df = X_data.loc[total_extended]
        extra_df["y"] = extra_targ
        
        return extra_df, total_extended