import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import shap

from data import compute_features
from models import (
    create_transformer_model,
    create_temporal_fusion_model,
    create_lightweight_model,
    create_ensemble_model
)
from utils import logger, load_config

config = load_config()
tr = config["training"]

class TrainWorker(QThread):
    finished = pyqtSignal(np.ndarray, float, float, float, np.ndarray, object)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, data, forecast_days,
                 model_type="ensemble", time_steps=None,
                 epochs=None, ensemble_size=3, uncertainty_samples=None):
        super().__init__()
        self.data = data
        self.forecast_days = forecast_days
        self.model_type = model_type
        self.time_steps = time_steps or tr["time_steps"]
        self.epochs = epochs or tr["default_epochs"]
        self.ensemble_size = ensemble_size
        self.uncertainty_samples = uncertainty_samples or tr["uncertainty_samples"]

    def run(self):
        try:
            df = self.data
            dataset = df.values
            names = df.columns
            if len(dataset) < self.time_steps + 1:
                self.error.emit("Not enough data for training.")
                return

            scaler = RobustScaler()
            scaled = scaler.fit_transform(dataset)
            self.progress.emit(10)

            # sequences
            X, y = [], []
            for i in range(self.time_steps, len(scaled)):
                X.append(scaled[i-self.time_steps:i])
                y.append(scaled[i,0])
            X, y = np.array(X), np.array(y)
            self.progress.emit(20)

            split_idx = int(len(X) * tr["train_split"])
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            self.progress.emit(30)

            # models
            if self.model_type=="transformer":
                models = [create_transformer_model(X_train.shape[1:],1)]
            elif self.model_type=="lightweight":
                models = create_ensemble_model(X_train.shape[1:],"lightweight",1)
            elif self.model_type=="single":
                models = create_ensemble_model(X_train.shape[1:],"single",1)
            else:
                models = create_ensemble_model(X_train.shape[1:], self.model_type, self.ensemble_size)

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"])
            ]

            for idx,m in enumerate(models):
                m.fit(X_train,y_train,
                      validation_data=(X_val,y_val),
                      epochs=self.epochs,
                      batch_size=tr["batch_size"],
                      callbacks=callbacks, verbose=0)
                if len(models)>1:
                    pct = 30 + int((idx+1)/len(models)*40)
                    self.progress.emit(pct)

            # val preds
            preds = np.stack([m.predict(X_val).flatten() for m in models],axis=1)
            ens = preds.mean(axis=1)

            tmp = np.zeros((len(ens), scaled.shape[1]))
            tmp[:,0]=ens
            inv_preds = scaler.inverse_transform(tmp)[:,0]

            tmpy = np.zeros_like(tmp)
            tmpy[:len(y_val),0]=y_val
            inv_y = scaler.inverse_transform(tmpy)[:len(y_val),0]

            rmse = np.sqrt(mean_squared_error(inv_y,inv_preds))
            mae = mean_absolute_error(inv_y,inv_preds)
            mape = mean_absolute_percentage_error(inv_y,inv_preds)*100
            self.progress.emit(70)

            # forecast
            fut = np.zeros((self.forecast_days,len(models),self.uncertainty_samples))
            seq = scaled[-self.time_steps:].reshape(1,self.time_steps,scaled.shape[1])
            for d in range(self.forecast_days):
                for mi,m in enumerate(models):
                    for s in range(self.uncertainty_samples):
                        fut[d,mi,s]=m.predict(seq)[0,0]
                meanp = fut[d].mean()
                nr = seq[0,-1].copy(); nr[0]=meanp
                seq = np.concatenate([seq[:,1:,:],nr.reshape(1,1,-1)],axis=1)
            means = fut.mean((1,2)); stds = fut.std((1,2))
            tmpf = np.zeros((len(means),scaled.shape[1])); tmpf[:,0]=means
            inv_f = scaler.inverse_transform(tmpf)[:,0]
            self.progress.emit(90)

            # shap
            try:
                bg = X_train[np.random.choice(len(X_train), tr["shap_background_size"], replace=False)]
                expl = shap.GradientExplainer(models[0], bg)
                sv = expl.shap_values(X_val[:50])
                imp = np.abs(sv[0]).mean((0,1))
                tot = imp.sum()
                feat_imp = {names[i]:(imp[i]/tot)*100 for i in range(len(names))}
            except Exception:
                logger.warning("SHAP failed")
                corr={}
                for i,col in enumerate(names[1:],start=1):
                    corr[col]=abs(np.corrcoef(dataset[:,i],dataset[:,0])[0,1])
                tot=sum(corr.values())
                feat_imp={k:(v/tot)*100 for k,v in corr.items()}

            self.progress.emit(100)
            self.finished.emit(inv_f,rmse,mae,mape,stds,feat_imp)

        except Exception as e:
            logger.exception("Training error")
            self.error.emit(str(e))

class TestWorker(QThread):
    finished = pyqtSignal(float,float,float,float)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self,data,model_type="ensemble",time_steps=None,epochs=None):
        super().__init__()
        self.data=data
        self.model_type=model_type
        self.time_steps=time_steps or tr["time_steps"]
        self.epochs=epochs or tr["default_epochs"]

    def run(self):
        try:
            if len(self.data)<self.time_steps+1:
                self.error.emit("Not enough data.")
                return
            arr=self.data.values
            actual=arr[-1,0]
            train=arr[:-1]
            self.progress.emit(10)
            scaler=RobustScaler()
            scaled=scaler.fit_transform(train)
            X,y=[],[]
            for i in range(self.time_steps,len(scaled)):
                X.append(scaled[i-self.time_steps:i])
                y.append(scaled[i,0])
            X,y=np.array(X),np.array(y)
            self.progress.emit(30)
            if self.model_type=="lightweight":
                m=create_lightweight_model((self.time_steps,scaled.shape[1]),1)
            elif self.model_type=="transformer":
                m=create_transformer_model((self.time_steps,scaled.shape[1]),1)
            else:
                m=create_temporal_fusion_model((self.time_steps,scaled.shape[1]),1)
            callbacks=[
                EarlyStopping(monitor="loss",patience=tr["patience_early_stopping"],restore_best_weights=True),
                ReduceLROnPlateau(monitor="loss",factor=tr["factor_reduce_lr"],patience=tr["patience_reduce_lr"],min_lr=tr["min_lr"])
            ]
            m.fit(X,y,epochs=self.epochs,batch_size=tr["batch_size"],callbacks=callbacks,verbose=0)
            self.progress.emit(70)
            seq=scaled[-self.time_steps:].reshape(1,self.time_steps,scaled.shape[1])
            ps=m.predict(seq)[0,0]
            row=np.zeros((1,scaled.shape[1])); row[0,0]=ps
            pred=scaler.inverse_transform(row)[0,0]
            ae=abs(pred-actual)
            re=ae/actual*100
            self.progress.emit(100)
            self.finished.emit(pred,actual,ae,re)
        except Exception as e:
            logger.exception("Testing error")
            self.error.emit(str(e))
