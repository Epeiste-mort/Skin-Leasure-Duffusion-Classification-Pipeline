from imports import *
from airflow_utils.func import transform

load_dotenv()
matplotlib.use("Agg")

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
        
        self.metadata = pd.read_csv(os.path.join(DATASET_PATH, "metadata.csv"))

    def run(self, df_size: int, plot_distr: bool):
        df_size = int(df_size)
        
        if len(self.metadata) < df_size:
            df_size = len(self.metadata)
            print(f"Using max available size - {df_size}, since df_size is greater than the total dataset size...")
        else:
            self.metadata = (
                self.metadata
                .groupby("diagnostic", group_keys=False)
                .sample(frac=df_size/len(self.metadata), random_state=42)
            )
            
        if plot_distr:
            self.if_plot = True

        return self.__preproc()

    def __plot_distr(self, data, filename: str = "pad_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "plots", "pad_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        plot_data = data["diagnostic"].value_counts().to_frame("count").reset_index()
        plot_data.columns = ["diagnostic", "count"]
        ax = sns.barplot(data=plot_data, x="diagnostic", y="count", label="Original", ax=axes, zorder=2)
        
        for container in ax.containers:
            ax.bar_label(container)
        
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
        
        train_df_copy = train_df.copy()
        test_df_copy = test_df.copy()

        nan_count = train_df_copy.isna().sum().sum() + test_df_copy.isna().sum().sum()

        print("Nan check is being performed... Nan count:", nan_count) # проверим на наличие пропущенных значений после обработки изображений

        if nan_count > 0:
            print(f"Warning: {nan_count} NaN values found in the dataset after processing images.")
            print(train_df_copy.isna().sum())
            print(test_df_copy.isna().sum())

        self.__plot_distr(
            data=preproc_df_copy.loc[train_df_copy.index],
            filename="pad_train_distribution.png"
        ) if self.if_plot == True else ...

        self.__plot_distr(
            data=preproc_df_copy.loc[test_df_copy.index],
            filename="pad_test_distribution.png"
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