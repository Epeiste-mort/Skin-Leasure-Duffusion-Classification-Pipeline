from imports import *
from training_metadata.config import StaticCFG, get_optimizer

BATCH_NUM_LOG = 10

class SkinClassifier(LightningModule):
    class Head(nn.Module):
        def __init__(self, in_features):
            super().__init__()
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(in_features, 1)
            
        def forward(self, x):
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            
            return x
    
    def __init__(self, in_features, criterion, hyperparams, model_name: str = "resnet50"):        
        super().__init__()
        
        self.pred_true_df = {"y_true":[], "y_pred": []}
        self.model_name = model_name
        self.hyperparams = hyperparams
        
        match model_name:
            case "resnet50":
                self.backbone = SkinClassifier.__removing_head(StaticCFG.MODEL1)
            case "densenet121":
                self.backbone = SkinClassifier.__removing_head(StaticCFG.MODEL2)
            case "efficientnet_b0":
                self.backbone = SkinClassifier.__removing_head(StaticCFG.MODEL3)    
                
        self.head = SkinClassifier.Head(in_features=in_features)
        
        self.loss_fn = criterion        
        
        self.val_prec_metrics = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
        self.test_prec_metrics = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
        
        self.val_acc_metrics = BinaryAccuracy()
        self.test_acc_metrics = BinaryAccuracy()
        
    @staticmethod
    def __removing_head(model):
        children = list(model.children())
        if len(children) == 2:  # densenet: [features, classifier]
            return nn.Sequential(*children[:-1])  # оставляем только features
        return nn.Sequential(*children[:-2])  # resnet, efficientnet: убираем avgpool и classifier
    
    def __count_f1(self, precision, recall):
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    def __precall_stats(self, y_pred, y_true):        
        TP_targ = ((y_pred == 1) & (y_true == 1)).sum().item() # true positives для target
        FN_targ = ((y_pred == 0) & (y_true == 1)).sum().item() # false negatives для target
        FP_targ = ((y_pred == 1) & (y_true == 0)).sum().item() # false positives для target
        TN_targ = ((y_pred == 0) & (y_true == 0)).sum().item() # true negatives для target
                
        return TP_targ, FN_targ, FP_targ, TN_targ
    
    def __prob_from_logits(self, logits):
        probs = torch.sigmoid(logits) # превращаем логиты в вероятности
        probs = (probs >= 0.5).float() # порог для классификации
        
        return probs 
    
    def base_step(self, batch, batch_idx, operation_name: str = "train"):
        X_data, y_data = batch
        logits = self(X_data)
        
        logits = logits.squeeze(1)
        
        loss = self.loss_fn(logits, y_data)  
        
        self.log(f"{operation_name}_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        
        return loss, logits
    
    def training_step(self, batch, batch_idx):
        loss, _ = self.base_step(batch, batch_idx, operation_name="train")

        if batch_idx % BATCH_NUM_LOG == 0:
            print(f"[train] batch={batch_idx} train_loss={loss.item()}")

        return loss
    
    def validation_step(self, batch, batch_idx):
        _, y_data = batch
        loss, logits = self.base_step(batch, batch_idx, operation_name="val")
        
        y_pred = self.__prob_from_logits(logits)

        self.val_acc_metrics.update(y_pred.cpu(), y_data.cpu())
        tp, fn, fp, tn = self.__precall_stats(y_pred, y_data)
        
        self.pred_true_df["y_true"].append(y_data.cpu().numpy())
        self.pred_true_df["y_pred"].append(y_pred.cpu().numpy())
        
        self.val_prec_metrics["TP"] += tp
        self.val_prec_metrics["FN"] += fn
        self.val_prec_metrics["FP"] += fp
        self.val_prec_metrics["TN"] += tn
        
        if batch_idx % BATCH_NUM_LOG == 0:
            print(f"[val] batch={batch_idx} val_loss={loss.item()}")
        
        return loss
    
    def test_step(self, batch, batch_idx):
        _, y_data = batch
        loss, logits = self.base_step(batch, batch_idx, operation_name="test")

        y_pred = self.__prob_from_logits(logits)
        
        self.test_acc_metrics.update(y_pred.cpu(), y_data.cpu())
        tp, fn, fp, tn = self.__precall_stats(y_pred, y_data)
        
        self.test_prec_metrics["TP"] += tp
        self.test_prec_metrics["FN"] += fn
        self.test_prec_metrics["FP"] += fp
        self.test_prec_metrics["TN"] += tn
        
        if batch_idx % BATCH_NUM_LOG == 0:  
            print(f"[test] batch={batch_idx} test_loss={loss.item()}")
                
        return loss
    
    def on_train_epoch_start(self):
        print(f"__________Train Epoch №{self.current_epoch} Started__________")
    
    def on_validation_epoch_start(self):
        print(f"__________Validation Epoch №{self.current_epoch} Started__________")
        
        self.val_prec_metrics["TP"] = 0
        self.val_prec_metrics["FN"] = 0
        self.val_prec_metrics["FP"] = 0
        self.val_prec_metrics["TN"] = 0
        
        self.val_acc_metrics.reset()
        
    def on_test_epoch_start(self):
        print(f"__________Test Epoch №{self.current_epoch} Started__________")
        
        self.test_prec_metrics["TP"] = 0
        self.test_prec_metrics["FN"] = 0
        self.test_prec_metrics["FP"] = 0
        self.test_prec_metrics["TN"] = 0
        
        self.test_acc_metrics.reset()
    
    def on_train_epoch_end(self):
        print(f"__________Train Epoch №{self.current_epoch} Finished__________")
    
    def on_validation_epoch_end(self):
        val_specificity = (self.val_prec_metrics["TN"] / (self.val_prec_metrics["TN"] + self.val_prec_metrics["FP"])
                         if (self.val_prec_metrics["TN"] + self.val_prec_metrics["FP"]) > 0 else 0.0)
        val_sensitivity = (self.val_prec_metrics["TP"] / (self.val_prec_metrics["TP"] + self.val_prec_metrics["FN"]) 
                      if (self.val_prec_metrics["TP"] + self.val_prec_metrics["FN"]) > 0 else 0.0)
        val_balanced_accuracy = (val_sensitivity + val_specificity) / 2
                
        val_acc = self.val_acc_metrics.compute().item()
        
        print(f"[val] val_acc={val_acc}, val_specificity={val_specificity}, val_sensitivity={val_sensitivity}, val_balanced_accuracy={val_balanced_accuracy}")
        
        self.log("val_acc", val_acc, prog_bar=True, logger=True)
        self.log("val_specificity", val_specificity, prog_bar=True, logger=True)
        self.log("val_sensitivity", val_sensitivity, prog_bar=True, logger=True)
        self.log("val_balanced_accuracy", val_balanced_accuracy, prog_bar=True, logger=True)  
        
        print(f"__________Validation Epoch №{self.current_epoch} Finished__________")
    
    def on_test_epoch_end(self):
        test_specificity = (self.test_prec_metrics["TN"] / (self.test_prec_metrics["TN"] + self.test_prec_metrics["FP"])
                         if (self.test_prec_metrics["TN"] + self.test_prec_metrics["FP"]) > 0 else 0.0)
        test_sensitivity = (self.test_prec_metrics["TP"] / (self.test_prec_metrics["TP"] + self.test_prec_metrics["FN"]) 
                      if (self.test_prec_metrics["TP"] + self.test_prec_metrics["FN"]) > 0 else 0.0)
        test_balanced_accuracy = (test_sensitivity + test_specificity) / 2
                
        test_acc = self.test_acc_metrics.compute().item()
        
        print(f"[test] test_acc={test_acc}, test_specificity={test_specificity}, test_sensitivity={test_sensitivity}, test_balanced_accuracy={test_balanced_accuracy}")
        
        self.log("test_acc", test_acc, prog_bar=True, logger=True)
        self.log("test_specificity", test_specificity, prog_bar=True, logger=True)
        self.log("test_sensitivity", test_sensitivity, prog_bar=True, logger=True)
        self.log("test_balanced_accuracy", test_balanced_accuracy, prog_bar=True, logger=True)    
        
        print(f"__________Test Epoch №{self.current_epoch} Finished__________")

    def forward(self, x):
        features = self.backbone(x)
        
        return self.head(features)
    
    def configure_optimizers(self):
        optimizer = get_optimizer(self, self.hyperparams["lr"])
        
        return optimizer

def collate_fn(batch):
    X_data, y_data = zip(*batch)
    
    X_data = torch.stack(X_data)
    y_data = torch.stack(y_data)
    
    return X_data, y_data

def dataloaders_define(pipeline_config, train_dataset, val_dataset, test_dataset):
    train_dataloader = DataLoader(train_dataset, batch_size=pipeline_config["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=pipeline_config["batch_size"], shuffle=False, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=pipeline_config["batch_size"], shuffle=False, collate_fn=collate_fn)
    
    return {"val_dataloader": val_dataloader, "test_dataloader": test_dataloader, "train_dataloader": train_dataloader}

def train_test__model(
    id,
    model, 
    dataloaders, 
    hyperparams, 
    target_class, 
    experiment_name: str = "experiment_1", 
    op_type: str = "train"):
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"training_metadata/checkpoints/{experiment_name}",
        filename=f"{model.model_name}__{target_class}",
        monitor="val_sensitivity",
        mode="max",
        save_top_k=1,
    ) if op_type == "train" else None
    
    logger = TensorBoardLogger(
        save_dir="training_metadata/lightning_logs",
        name=experiment_name,
        version=f"{id}__{model.model_name}_{target_class}"
    )
    
    trainer = Trainer(
        max_epochs=hyperparams["epochs"],
        logger=logger,
        callbacks=[checkpoint_callback] if checkpoint_callback else [],
        log_every_n_steps=2,
        accelerator=StaticCFG.DEVICE
    )
    
    if op_type == "train":
        trainer.fit(model, dataloaders["train_dataloader"], dataloaders["val_dataloader"])
    elif op_type == "test":
        trainer.test(model, dataloaders["test_dataloader"])
    