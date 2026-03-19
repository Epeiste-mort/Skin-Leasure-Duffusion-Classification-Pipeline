import pandas as pd
import os
import numpy as np
from PIL import Image
from airflow_utils.func import transform, augment, to_pil
import seaborn as sns
import matplotlib.pyplot as plt

class HAM():
    def __init__(self):
        DATASET_PATH = r"datasets\HAM10000"
        IMAGES_DIR1 = r"datasets\HAM10000\HAM10000_images_part_1"
        IMAGES_DIR2 = r"datasets\HAM10000\HAM10000_images_part_2"

        self.target_dir1 = lambda x: os.path.join(IMAGES_DIR1, x + ".jpg")
        self.target_dir2 = lambda x: os.path.join(IMAGES_DIR2, x + ".jpg")
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "HAM10000_metadata.csv"))

        self.if_plot = False
    
    def run(self, df_size: int, plot_distr: bool = False):
        if len(self.metadata) < df_size or df_size < 500:
            raise ValueError(f"df_size must be between 500 and {len(self.metadata)}")
        else:
            self.metadata = (
                self.metadata
                .groupby("dx_type", group_keys=False)
                .apply(lambda x: x.sample(frac=df_size/len(self.metadata), random_state=42))
            )
        
        if plot_distr:
            self.__plot_distr(
                data=self.metadata,
                size=df_size
            )

            self.if_plot = True

        return self.__preproc()

    def __plot_distr(self, data, size, if_augmented: bool = False, index_to_del = None, idx_aug = None):
        plt.figure(figsize=(10, 5))
        
        if if_augmented:
            dx_data = self.metadata["dx"].drop(index=index_to_del) # получаем вначале для df_encoded
            dx_data = pd.concat([dx_data, dx_data.loc[idx_aug]]) # и объединяем с расширенным

            dx_data = dx_data.loc[data.index]
            plot_data = dx_data.value_counts().rename_axis('dx').reset_index(name='count')

            ax = sns.barplot(data=plot_data, x="dx", y="count")

            for container in ax.containers:
                ax.bar_label(container)

            plt.title(f"Распределение классов в датасете HAM10000 после аугментации (sample={size})")
            plt.savefig(f"aug-ham_plot{size}.png")        
        else:
            data=data["dx"].value_counts().reset_index() # посмотрим на количество представленных классов 

            ax = sns.barplot(data=data, x="dx", y="count")

            for container in ax.containers:
                ax.bar_label(container)

            plt.title(f"Распределение классов в датасете HAM10000 до аугментации (sample={size})")
            plt.savefig(f"orig-ham_plot{size}.png")

    def __preproc(self):
        # удаляем каждый второй элемент из класса "nv"
        index_to_del = self.metadata[self.metadata["dx"] == "nv"].iloc[::2].index 
        df_proc = self.metadata.drop(index=index_to_del) # удаляем отобранные элементы
        location_img = self.metadata["image_id"].drop(index=index_to_del)
        
        aug_indexes = HAM.__augment(df_proc)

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

        aug_df = HAM.__augment(df_proc=df_encoded, targ_df=targ_df, idx_aug=aug_indexes)

        final_df = pd.concat([df_encoded, aug_df])

        train_df, test_df = self.__splitting(
            idx_aug=aug_indexes,
            idx_delete=index_to_del,
            final_df=final_df
        )

        self.__plot_distr(
            data=train_df,
            size=len(train_df),
            if_augmented = True,
            index_to_del = index_to_del,
            idx_aug = aug_indexes
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=test_df,
            size=len(test_df),
            if_augmented = True,
            index_to_del = index_to_del,
            idx_aug = aug_indexes
        ) if self.if_plot == True else ...

        print("Preprocessing finished succesfully...")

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
    def __augment(df_proc: pd.DataFrame, targ_df: pd.DataFrame = None, idx_aug = None):
        np.random.seed(54)

        if targ_df is None:
            sampler = lambda class_name, target_num: df_proc[df_proc["dx"] == class_name].sample(n=np.abs((target_num - df_proc["dx"].value_counts().loc[class_name])), replace=True).index

            akiek_val = (np.abs(df_proc["dx"].value_counts().loc["bcc"] - (df_proc["dx"].value_counts().loc["bcc"] % 10))).T

            akiek_extended = sampler("akiec", akiek_val)
            vasc_extended = sampler("vasc", np.random.randint(low=round(akiek_val // 2.5), high=round(akiek_val // 2)))
            df_extended = sampler("df", np.random.randint(low=round(akiek_val // 2.5), high=round(akiek_val // 2)))

            total_extended = np.concatenate([akiek_extended, vasc_extended, df_extended])
            return total_extended
        else:
            extra_targ = targ_df.loc[idx_aug].apply(lambda x: augment(to_pil(x)))
            extra_df = df_proc.loc[idx_aug]
            extra_df["y"] = extra_targ

            return extra_df





