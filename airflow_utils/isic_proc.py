from imports import *
from airflow_utils.func import transform
from sklearn.utils._param_validation import InvalidParameterError

load_dotenv()
matplotlib.use("Agg")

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

        self.if_plot = False

    def run(self, df_size: int, plot_distr: bool):
        df_size = int(df_size)

        if plot_distr:
            self.if_plot = True
        
        return self.__preproc(df_size)
    
    def __plot_distr(self, data, filename: str = "isic_distribution.png"):
        plt.figure(figsize=(10, 5))
        
        OUTPUT_DIR = os.path.join(os.getcwd(), "plots", "isic_plots")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        fig, axes = plt.subplots(1, 1)
        
        plot_data = data["dx"].value_counts().reset_index(name='count')
        ax = sns.barplot(data=plot_data, x="dx", y="count", label="Original", ax=axes, zorder=2)
        
        for container in ax.containers:
            ax.bar_label(container)
        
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
        
        if df_size < len(train_df) + len(test_df):
            test_df, train_df = self.__splitting(train_df=train_df, test_df=test_df, 
                                                df_size=df_size, data_cut=True)
        else:
            size = len(train_df) + len(test_df)
            
            print(f"Using max available size - {size}, since df_size is greater than the total dataset size...")

        self.train_df = train_df
        self.test_df = test_df

        test_df["y"] = test_df["y"].apply(lambda x: transform(Image.open(x)))
        train_df["y"] = train_df["y"].apply(lambda x: transform(Image.open(x)))

        nan_count = train_df.isna().sum().sum() + test_df.isna().sum().sum()
        
        print("Nan check is being performed... Nan count:", nan_count) # проверим на наличие пропущенных значений после обработки изображений

        if nan_count > 0:
            print(f"Warning: {nan_count} NaN values found in the dataset after processing images.")
            print(train_df.isna().sum())
            print(test_df.isna().sum())

        self.__plot_distr(
            data=self.train_df,
            filename="isic_train_distribution.png"
        ) if self.if_plot == True else ...
        
        self.__plot_distr(
            data=self.test_df,
            filename="isic_test_distribution.png",
        ) if self.if_plot == True else ...
        
        test_df = pd.get_dummies(test_df, columns=["dx"], dtype=int)
        train_df = pd.get_dummies(train_df, columns=["dx"], dtype=int)
        
        self.__save_data(train_df, test_df)

        print("Preprocessing ISIC finished succesfully...")

    def __save_data(self, train_df, test_df):
        torch.save(train_df, self.COMPRESSED_DIR + r"/isic_train.pt")
        torch.save(test_df, self.COMPRESSED_DIR + r"/isic_test.pt")
        
        print(f"ISIC train set size: {len(train_df)}, ISIC test set size: {len(test_df)} saved in compressed/.")

    def __splitting(self, train_df: pd.DataFrame = None, test_df: pd.DataFrame = None, df_size = None, data_cut: bool = False):
        if data_cut:
            merged_df = pd.concat([train_df, test_df])

            try:
                reduced_df, _ = train_test_split(
                    merged_df,
                    test_size=len(merged_df) - df_size,
                    stratify=merged_df["dx"], # стратифицируем
                    random_state=42
                )
            except InvalidParameterError as e:
                print(f"Warning: {e}. Proceeding with non-stratified split.")
                
                test_df, train_df = pd.DataFrame(
                    index=range(self.MAX_VALUE), columns=self.FOLDERS), pd.DataFrame(index=range(self.MAX_VALUE), 
                    columns=self.FOLDERS
                )
                    
                return test_df, train_df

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