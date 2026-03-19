import pandas as pd
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil

class HAM():
    def __init__(self):
        DATASET_PATH = r"datasets\HAM10000"
        IMAGES_DIR1 = r"datasets\HAM10000\HAM10000_images_part_1"
        IMAGES_DIR2 = r"datasets\HAM10000\HAM10000_images_part_2"

        self.target_dir1 = lambda x: os.path.join(IMAGES_DIR1, x + ".jpg")
        self.target_dir2 = lambda x: os.path.join(IMAGES_DIR2, x + ".jpg")
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "HAM10000_metadata.csv"))
    
    def run(self, df_size: int):
        if len(self.metadata) < df_size or df_size <= 0:
            raise ValueError(f"df_size must be between 0 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("dx", group_keys=False)
                .apply(lambda x: x.sample(frac=df_size/len(self.metadata), random_state=42))
            )
        
        return self.__preproc()

    def __preproc(self):
        # удаляем каждый второй элемент из класса "nv"
        index_to_del = self.metadata[self.metadata["dx"] == "nv"].iloc[::2].index 
        df_proc = self.metadata.drop(index=index_to_del) # удаляем отобранные элементы
        location_img = self.metadata["image_id"].drop(index=index_to_del)
        
        aug_indexes = HAM.__augment(df_proc)

        # удаляем ненужные колонки
        preproc_df = self.metadata.drop(columns=["lesion_id", "dx_type", "image_id"])
        # делаем one-hot
        df_encoded = pd.get_dummies(preproc_df, columns=["dx", "localization", "sex"], dtype=int) 

        targ_df = location_img.apply(
            lambda x: transform(Image.open(self.target_dir1(x))) 
            if os.path.exists(self.target_dir1(x)) else None
        )

        nan_found = targ_df[targ_df.isna() == True].index # маска для поиска пропущенных значений
        targ_df[nan_found] = location_img.loc[nan_found].apply(lambda x: transform(Image.open(self.target_dir2(x)))) # помещаем найденные изображения в соответствующие позиции None

        aug_df = HAM.__augment(df_proc=df_encoded, targ_df=targ_df)

        final_df = pd.concat([aug_df, df_encoded])

        train_df, test_df = self.__splitting(
            idx_aug=aug_indexes,
            idx_delete=index_to_del,
            final_df=final_df
        )

        return train_df, test_df
    
    def __splitting(self, idx_aug, idx_delete, final_df: pd.DataFrame):
        from sklearn.model_selection import train_test_split
        
        dx_data = self.metadata["dx"].drop(index=idx_delete) # получаем вначале для df_encoded
        dx_data = pd.concat([dx_data, dx_data.loc[idx_aug]]) # и объединяем с расширенным

        train_df, test_df = train_test_split(
            final_df,
            test_size=0.2,
            stratify=dx_data, # стратифицируем
            random_state=42
        )

        return train_df, test_df

    @staticmethod
    def __augment(df_proc: pd.DataFrame, targ_df: pd.DataFrame = None):
        np.random.seed(54)

        if not targ_df:
            sampler = lambda class_name, target_num: df_proc[df_proc["dx"] == class_name].sample(n=(target_num - df_proc["dx"].value_counts().loc[class_name])).index

            akiek_extended = sampler("akiec", 500)
            vasc_extended = sampler("vasc", np.random.randint(low=200, high=250))
            df_extended = sampler("df", np.random.randint(low=200, high=250))

            total_extended = np.concatenate([akiek_extended, vasc_extended, df_extended])
            return total_extended
        else:
            extra_targ = targ_df.loc[total_extended].apply(lambda x: augment(to_pil(x)))
            extra_df = df_proc.drop(columns=["y"]).loc[total_extended]
            extra_df["y"] = extra_targ

            return extra_df





