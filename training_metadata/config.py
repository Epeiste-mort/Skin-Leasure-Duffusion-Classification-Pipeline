from imports import *

def get_criterion(num_targets, num_others):
    # если others сильно больше чем targets то штраф будет кратно больше
    
    num_targets = float(max(1.0, num_targets))
    num_others = float(max(0.0, num_others))
    
    pos_weight = torch.tensor(
        [num_others / num_targets], 
        dtype=torch.float32,
        device=StaticCFG.DEVICE
    )
    
    return BCEWithLogitsLoss(pos_weight=pos_weight)

def get_optimizer(model, lr):
    return Adam(model.parameters(), lr=lr)

@dataclass
class StaticCFG:
    CLASSES = ["dx_akiec", "dx_bcc", "dx_mel", "dx_nv", "dx_scc", "dx_sk", "dx_pbk", "dx_vasc", "dx_df", "dx_bkl"]
    
    OTHERS = ["localization_abdomen", "localization_back", "localization_chest", "localization_ear", "localization_face",
              "localization_foot", "localization_genital", "localization_hand", "localization_lower extremity", "localization_neck", "localization_scalp",
              "localization_trunk", "localization_unknown", "localization_upper extremity", "sex_female", "sex_male", "sex_unknown"]
        
    SEED: int = 42
    NUM_WORKERS: int = 2
    GPUS: int = 2
    
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    MODEL1 = None
    MODEL2 = None
    MODEL3 = None
    
    @classmethod
    def models_load(cls):        
        cls.MODEL1 = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        cls.MODEL2 = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT)
        cls.MODEL3 = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.DEFAULT)
        
        print(f"Models are loaded: {cls.MODEL1.__class__.__name__}, {cls.MODEL2.__class__.__name__}, {cls.MODEL3.__class__.__name__}.")
        
PIPE_TYPE = ["IMAGE_GEN", "IMAGE_CLASS"]

def return_params_template():
    MODELS = ["resnet50", "densenet201", "efficientnet_v2_l"]
    hyperparams_list = []
    
    for model in MODELS:
        hyperparams = {
        "lr": 1e-4,
        "epochs": 25,
        "batch_size": 16,
        "dropout": 0.1,
        "model_name": None,
        }  
        
        hyperparams["model_name"] = model
        hyperparams_list.append(hyperparams)
    
    return hyperparams_list
