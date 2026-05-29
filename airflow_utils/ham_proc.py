from imports import *
from airflow_utils.func import transform, augment, to_pil

load_dotenv()
matplotlib.use("Agg")

class HAM():
    def __init__(self):
        DATASET_PATH = os.environ.get("HAM_DATASET_PATH")
        IMAGES_DIR1 = os.environ.get("HAM_IMAGES_DIR1")
        IMAGES_DIR2 = os.environ.get("HAM_IMAGES_DIR2")
        self.COMPRESSED_DIR = os.path.join(os.getcwd(), "compressed")

        self.target_dir1 = lambda x: os.path.join(IMAGES_DIR1, x + ".jpg")
        self.target_dir2 = lambda x: os.path.join(IMAGES_DIR2, x + ".jpg")
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "HAM10000_metadata.csv"))

        self.if_plot = False
        
        self.df_size = None
        self.extra_enfillment = 50
    
    def run(self, df_size: int, plot_distr: bool):
        df_size = int(df_size)
        self.df_size = df_size
        
        print(f"Metadata shape: {self.metadata.shape}...")
        
        if len(self.metadata) < df_size:
            df_size = len(self.metadata)
            print(f"Using max available size - {df_size}, since df_size is greater than the total dataset size...")
        else:
            proc_metadata = (
                self.metadata
                .groupby("dx_type", group_keys=False)
                .apply(lambda x: x.sample(frac=df_size/len(self.metadata), random_state=42))
            )
            
        if plot_distr:
            self.if_plot = True
        
        return self.__preproc(proc_metadata)

    def __plot_distr(self, proc_metadata, data = None, label: str = None, filename: str = "ham_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "plots", "ham_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        if data is None:
            data = proc_metadata["dx"].value_counts().reset_index() # посмотрим на количество представленных классов 

            ax = sns.barplot(data=data, x="dx", y="count", ax=axes, zorder=2)
        else:
            data = data["dx"].value_counts().reset_index()
            
            ax = sns.barplot(data=data, x="dx", y="count", ax=axes, zorder=2)   
        
        for container in ax.containers:
            ax.bar_label(container)
        
        plt.tight_layout()
        plt.title(label)
        fig.savefig(os.path.join(OUTPUT_DIR, filename))
        plt.close(fig)

        print(f"Plot saved in {os.path.join(OUTPUT_DIR, filename)}.")

    def __preproc(self, proc_metadata):
        location_img = proc_metadata["image_id"]

        # удаляем ненужные колонки
        preproc_df = proc_metadata.drop(columns=["lesion_id", "image_id"])
        # делаем one-hot
        df_encoded = pd.get_dummies(preproc_df, columns=["dx", "localization", "sex"], dtype=int) 

        targ_df = location_img.apply(
            lambda x: transform(Image.open(self.target_dir1(x))) 
            if os.path.exists(self.target_dir1(x)) else None
        )

        nan_found = targ_df[targ_df.isna() == True].index # маска для поиска пропущенных значений
        targ_df[nan_found] = location_img.loc[nan_found].apply(lambda x: transform(Image.open(self.target_dir2(x)))) # помещаем найденные изображения в соответствующие позиции None

        df_encoded["y"] = targ_df
        
        nan_count = df_encoded.isna().sum().sum()
        
        print("Nan check is being performed... Nan count:", nan_count) # проверим на наличие пропущенных значений после обработки изображений
        
        if nan_count > 0:
            print(f"Warning: {nan_count} NaN values found in the dataset after processing images.")
            print(df_encoded.isna().sum())
        
        train_df, test_df = self.__splitting(
            final_df=df_encoded,
            proc_metadata=preproc_df
        )
        
        self.__plot_distr(
            data=proc_metadata.loc[train_df.index],
            filename="ham_train_distribution.png",
            proc_metadata=preproc_df
            
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=proc_metadata.loc[test_df.index],
            filename="ham_test_distribution.png",
            proc_metadata=preproc_df
        ) if self.if_plot == True else ...

        self.__save_data(train_df, test_df)
        
        print("Preprocessing HAM finished succesfully...")
              
    def __splitting(self, final_df: pd.DataFrame, proc_metadata):
        dx_data = proc_metadata["dx"] # получаем вначале для df_encoded

        try:
            train_df, test_df = train_test_split(
                final_df,
                test_size=0.2,
                stratify=dx_data, # стратифицируем
                random_state=42
            )
            
            return train_df, test_df
        except ValueError as e:
            raise ValueError(f"Размер датасета слишком мал для стратификации - присутствуют классы со значением равным 1.")
        
    def __save_data(self, train_df, test_df):
        torch.save(train_df, self.COMPRESSED_DIR + r"/ham_train.pt")
        torch.save(test_df, self.COMPRESSED_DIR + r"/ham_test.pt")
        
        print(f"HAM train set size: {len(train_df)}, HAM test set size: {len(test_df)} saved in compressed/.")



