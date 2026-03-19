import pandas as pd
from sklearn.model_selection import train_test_split
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil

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

    def run(self, df_size: int):
        if len(self.metadata) < df_size or df_size <= 0:
            raise ValueError(f"df_size must be between 0 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("diagnostic", group_keys=False)
                .apply(lambda x: x.sample(frac=df_size/len(self.metadata), random_state=42))
            )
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
        sampler_adv = lambda class_name, target_num: self.df[self.df["diagnostic"] == class_name].sample(n=(abs(target_num - self.df["diagnostic"].value_counts().loc[class_name])), replace=True).index

        scc_extended = sampler_adv("SCC", np.random.randint(low=200, high=250))
        mv_extended = sampler_adv("NEV", np.random.randint(low=200, high=250))
        bkl_extended = sampler_adv("SEK", np.random.randint(low=200, high=250))
        mel_extended = sampler_adv("MEL", 200)

        total_extended = np.concatenate([scc_extended, mv_extended, bkl_extended, mel_extended])
        
        extra_targ = y_data.loc[total_extended].copy().reset_index(drop=True)
        extra_targ = extra_targ.apply(lambda x: augment(x))

        extra_df = X_data.loc[total_extended]
        extra_df["y"] = extra_targ
        
        return extra_df, total_extended