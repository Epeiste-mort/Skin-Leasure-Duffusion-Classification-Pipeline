import pandas as pd
from sklearn.model_selection import train_test_split
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import matplotlib.pyplot as plt
import seaborn as sns

class PAD_UFES():
    def __init__(self):
        DATASET_PATH = r"datasets\PAD-UFES-20"

        self.RENAME_DICT1 = {
            "gender": "sex",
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
            "diagnostic_ACK": "akiec",  # actinic keratosis
            "diagnostic_BCC": "bcc",    # basal cell carcinoma
            "diagnostic_MEL": "mel",    # melanoma
            "diagnostic_NEV": "nv",     # nevus
            "diagnostic_SCC": "scc",    # squamous cell carcinoma
            "diagnostic_SEK": "sk",     # seborrheic keratosis
        }

        self.IMAGES_DIR = r"datasets\PAD-UFES-20\imgs" 

        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "metadata.csv"))

    def __plot_distr(self, data, size, if_augmented: bool = False, idx_aug = None):
        plt.figure(figsize=(10, 5))
        
        if if_augmented:
            dx_data = self.metadata["diagnostic"] # получаем вначале для df_encoded
            dx_data = pd.concat([dx_data, dx_data.loc[idx_aug]]) # и объединяем с расширенным

            dx_data = dx_data.loc[data.index]
            plot_data = dx_data.value_counts().rename_axis('diagnostic').reset_index(name='count')

            ax = sns.barplot(data=plot_data, x="diagnostic", y="count")

            for container in ax.containers:
                ax.bar_label(container)

            plt.title(f"Распределение классов в датасете PAD-UFES-20 после аугментации (sample={size})")
            plt.savefig(f"aug-pad_plot{size}.png")        
        else:
            data=data["diagnostic"].value_counts().reset_index() # посмотрим на количество представленных классов 

            ax = sns.barplot(data=data, x="diagnostic", y="count")

            for container in ax.containers:
                ax.bar_label(container)

            plt.title(f"Распределение классов в датасете PAD-UFES-20 до аугментации (sample={size})")
            plt.savefig(f"orig-pad_plot{size}.png")

    def run(self, df_size: int, plot_distr: bool = False):
        if len(self.metadata) < df_size or df_size < 500:
            raise ValueError(f"df_size must be between 500 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("diagnostic", group_keys=False)
                .sample(frac=df_size/len(self.metadata), random_state=42)
            )

        if plot_distr:
            self.__plot_distr(
                data=self.metadata,
                size=df_size
            )

            self.if_plot = True

        return self.__preproc(df_size)

    def __preproc(self, df_size: int):
        preproc_df = self.metadata.drop(columns=["lesion_id", "smoke", "drink", "background_father", 
                "background_mother", "pesticide", "skin_cancer_history",
                "cancer_history", "has_piped_water", "has_sewage_system", 
                "fitspatrick", "diameter_1", "diameter_2",
                "itch", "grew", "hurt", "changed", "bleed", "elevation",
                "patient_id", "biopsed"])

        mask = preproc_df["gender"].isna()
        preproc_df.loc[mask, "gender"] = "unknown"

        preproc_df = pd.get_dummies(preproc_df, columns=["region", "diagnostic", "gender"], dtype=int)

        preproc_df = preproc_df.rename(columns=self.RENAME_DICT1)
        preproc_df = preproc_df.rename(columns=self.RENAME_DICT2)
        preproc_df = preproc_df.rename(columns={"img_id":"y"})

        X_data, y_data = preproc_df.drop(columns=["y"]), preproc_df["y"]

        y_data = y_data.apply(lambda x: os.path.join(self.IMAGES_DIR, x))
        y_data = y_data.apply(lambda x: transform(Image.open(x)))

        aug_df, idx_aug = self.__augment(y_data=y_data, X_data=X_data)
        X_data["y"] = y_data

        final_df = pd.concat([aug_df, X_data])

        train_df, test_df = self.__splitting(
            idx_aug=idx_aug,
            final_df=final_df
        )

        self.__plot_distr(
            data=train_df,
            size=len(train_df),
            if_augmented = True,
            idx_aug = idx_aug
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=test_df,
            size=len(test_df),
            if_augmented = True,
            idx_aug = idx_aug
        ) if self.if_plot == True else ...

        print("Preprocessing finished succesfully...")

        return train_df, test_df
        
    def __splitting(self, idx_aug, final_df: pd.DataFrame):
        dx_data = pd.concat([self.metadata, self.metadata.loc[idx_aug]])["diagnostic"]

        train_df, test_df = train_test_split(
            final_df,
            test_size=0.2,
            stratify=dx_data, # стратифицируем
            random_state=42
        )

        return train_df, test_df

    def __augment(self, y_data: pd.DataFrame, X_data: pd.DataFrame):
        np.random.seed(54)
        
        sampler_adv = lambda class_name, target_num: self.metadata[self.metadata["diagnostic"] == class_name].sample(n=(abs(target_num - self.metadata["diagnostic"].value_counts().loc[class_name])), replace=True).index

        scc_val = (np.abs(self.metadata["diagnostic"].value_counts().loc["NEV"] - (self.metadata["diagnostic"].value_counts().loc["NEV"] % 10))).T        

        scc_extended = sampler_adv("SCC", np.random.randint(low=round(scc_val // 2.5), high=round(scc_val // 2)))
        mv_extended = sampler_adv("NEV", np.random.randint(low=round(scc_val // 2.5), high=round(scc_val // 2)))
        bkl_extended = sampler_adv("SEK", np.random.randint(low=round(scc_val // 2.5), high=round(scc_val // 2)))
        mel_extended = sampler_adv("MEL", scc_val)

        total_extended = np.concatenate([scc_extended, mv_extended, bkl_extended, mel_extended])
        
        extra_targ = y_data.loc[total_extended].copy().reset_index(drop=True)
        extra_targ = extra_targ.apply(lambda x: augment(to_pil(x)))

        extra_df = X_data.loc[total_extended]
        extra_df["y"] = extra_targ
        
        return extra_df, total_extended