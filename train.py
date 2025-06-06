import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import shap
import warnings

from models import (
    create_transformer_model,
    create_lightweight_model,
    create_temporal_fusion_model,
    create_ensemble_model
)
from utils import logger, load_config

# Suppress SHAP warnings about input structure
warnings.filterwarnings(
    "ignore",
    message="The structure of `inputs` doesn't match"
)

config = load_config()
tr = config["training"]

class TrainWorker(QThread):
    finished = pyqtSignal(
        np.ndarray, np.ndarray,   # preds_open, preds_close
        float, float, float,      # rmse_o, mae_o, mape_o
        float, float, float,      # rmse_c, mae_c, mape_c
        object, object            # uncertainty, feat_imp
    )
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, data, forecast_days,
                 model_type="ensemble", time_steps=None,
                 epochs=None, ensemble_size=None, uncertainty_samples=None,
                 cross_validate=False, tune_trials=0):
        super().__init__()
        self.data = data
        self.forecast_days = forecast_days
        self.model_type = model_type
        self.time_steps = time_steps or tr["time_steps"]
        self.epochs = epochs or tr["default_epochs"]
        self.ensemble_size = ensemble_size or tr.get("ensemble_size", 3)
        self.uncertainty_samples = uncertainty_samples or tr.get("uncertainty_samples", 50)
        self.cross_validate = cross_validate
        self.tune_trials = tune_trials or tr.get("hyperparam_trials", 0)

    def run(self):
        try:
            df = self.data
            dataset = df.values
            names = df.columns.tolist()
            if len(dataset) < self.time_steps + 1:
                self.error.emit("Not enough data for training.")
                return

            scaler = RobustScaler()
            scaled = scaler.fit_transform(dataset)
            self.progress.emit(10)

            # Identify target indices
            open_idx = names.index("Open") if "Open" in names else 0
            close_idx = names.index("Close")

            # Build sequences and targets
            X, y_o, y_c = [], [], []
            for i in range(self.time_steps, len(scaled)):
                X.append(scaled[i-self.time_steps:i])
                y_o.append(scaled[i, open_idx])
                y_c.append(scaled[i, close_idx])
            X = np.array(X)
            y_o = np.array(y_o)
            y_c = np.array(y_c)
            self.progress.emit(20)

            # Model factory
            def build_models(lr=None):
                if self.model_type == "transformer":
                    return [create_transformer_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "lightweight":
                    return [create_lightweight_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "single":
                    return [create_temporal_fusion_model((self.time_steps, scaled.shape[1]), 1, lr)]
                # ensemble
                return create_ensemble_model((self.time_steps, scaled.shape[1]), self.model_type, self.ensemble_size, 1, lr)

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"])
            ]

            def cross_validate_lr(lr, base_prog=20, prog_span=10):
                cv = TimeSeriesSplit(n_splits=tr.get("cross_val_splits", 3))
                scores = []
                for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
                    X_tr, X_va = X[train_idx], X[val_idx]
                    yo_tr, yo_va = y_o[train_idx], y_o[val_idx]
                    yc_tr, yc_va = y_c[train_idx], y_c[val_idx]
                    mo = build_models(lr)
                    mc = build_models(lr)
                    for m in mo:
                        m.fit(X_tr, yo_tr, validation_data=(X_va, yo_va),
                              epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
                    for m in mc:
                        m.fit(X_tr, yc_tr, validation_data=(X_va, yc_va),
                              epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
                    po = np.mean([m.predict(X_va).flatten() for m in mo], axis=0)
                    pc = np.mean([m.predict(X_va).flatten() for m in mc], axis=0)
                    tmp = np.zeros((len(po), scaled.shape[1]))
                    tmp[:, open_idx] = po
                    tmp[:, close_idx] = pc
                    inv_o = scaler.inverse_transform(tmp)[:, open_idx]
                    inv_c = scaler.inverse_transform(tmp)[:, close_idx]
                    tmp_true = np.zeros_like(tmp)
                    tmp_true[:, open_idx] = yo_va
                    tmp_true[:, close_idx] = yc_va
                    true_o = scaler.inverse_transform(tmp_true)[:, open_idx]
                    true_c = scaler.inverse_transform(tmp_true)[:, close_idx]
                    mape_o = mean_absolute_percentage_error(true_o, inv_o) * 100
                    mape_c = mean_absolute_percentage_error(true_c, inv_c) * 100
                    scores.append((mape_o + mape_c) / 2)
                    self.progress.emit(base_prog + int((fold/cv.n_splits)*prog_span))
                return np.mean(scores)

            best_lr = config["model_params"]["optimizer"]["learning_rate"]
            if self.tune_trials:
                lr_candidates = np.random.uniform(1e-4, 5e-3, self.tune_trials)
                best_score = float("inf")
                span = 20 / max(1, self.tune_trials)
                for i, lr in enumerate(lr_candidates):
                    score = cross_validate_lr(lr, base_prog=20 + int(i*span), prog_span=int(span))
                    if score < best_score:
                        best_score = score
                        best_lr = lr
                self.progress.emit(40)
            elif self.cross_validate:
                cross_validate_lr(best_lr, base_prog=20, prog_span=20)
                self.progress.emit(40)

            models_open = build_models(best_lr)
            models_close = build_models(best_lr)

            # Split train/val
            split = int(len(X) * tr["train_split"])
            X_train, X_val = X[:split], X[split:]
            yo_train, yo_val = y_o[:split], y_o[split:]
            yc_train, yc_val = y_c[:split], y_c[split:]

            for m in models_open:
                m.fit(X_train, yo_train, validation_data=(X_val, yo_val),
                      epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
            self.progress.emit(50)
            for m in models_close:
                m.fit(X_train, yc_train, validation_data=(X_val, yc_val),
                      epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
            self.progress.emit(70)

            # Validation predictions and inverse transform
            po_val = np.mean([m.predict(X_val).flatten() for m in models_open], axis=0)
            pc_val = np.mean([m.predict(X_val).flatten() for m in models_close], axis=0)
            tmp = np.zeros((len(po_val), scaled.shape[1]))
            tmp[:, open_idx] = po_val
            tmp[:, close_idx] = pc_val
            inv_o = scaler.inverse_transform(tmp)[:, open_idx]
            inv_c = scaler.inverse_transform(tmp)[:, close_idx]

            tmp_true = np.zeros_like(tmp)
            tmp_true[:len(yo_val), open_idx] = yo_val
            tmp_true[:len(yc_val), close_idx] = yc_val
            true_o = scaler.inverse_transform(tmp_true)[:len(yo_val), open_idx]
            true_c = scaler.inverse_transform(tmp_true)[:len(yc_val), close_idx]

            # Metrics
            rmse_o = np.sqrt(mean_squared_error(true_o, inv_o))
            mae_o = mean_absolute_error(true_o, inv_o)
            mape_o = mean_absolute_percentage_error(true_o, inv_o) * 100
            rmse_c = np.sqrt(mean_squared_error(true_c, inv_c))
            mae_c = mean_absolute_error(true_c, inv_c)
            mape_c = mean_absolute_percentage_error(true_c, inv_c) * 100

            # Forecast future days
            fut = []
            seq = scaled[-self.time_steps:].reshape(1, self.time_steps, scaled.shape[1])
            for _ in range(self.forecast_days):
                fo = np.mean([m.predict(seq)[0,0] for m in models_open])
                fc = np.mean([m.predict(seq)[0,0] for m in models_close])
                fut.append((fo, fc))
                newrow = seq[0,-1].copy()
                newrow[open_idx], newrow[close_idx] = fo, fc
                seq = np.concatenate([seq[:,1:,:], newrow.reshape(1,1,-1)], axis=1)
            fut = np.array(fut)
            tmp_f = np.zeros((len(fut), scaled.shape[1]))
            tmp_f[:, open_idx] = fut[:,0]
            tmp_f[:, close_idx] = fut[:,1]
            inv_fut = scaler.inverse_transform(tmp_f)
            means_open = inv_fut[:, open_idx]
            means_close = inv_fut[:, close_idx]
            stds = None

            # Feature importance via SHAP or fallback
            try:
                bg = X_train[np.random.choice(len(X_train), tr["shap_background_size"], replace=False)]
                expl = shap.GradientExplainer(models_open[0], bg)
                sv = expl.shap_values(X_val[:50])
                imp = np.abs(sv[0]).mean((0,1))
                tot = imp.sum()
                feat_imp = {names[i]: (imp[i]/tot)*100 for i in range(len(names))}
            except Exception as e:
                logger.warning(f"SHAP failed ({e}); falling back to correlations")
                corr = {}
                for i, col in enumerate(names[1:], start=1):
                    try:
                        val = abs(np.corrcoef(dataset[:, i], dataset[:, 0])[0, 1])
                        if np.isnan(val):
                            val = 0.0
                    except Exception:
                        val = 0.0
                    corr[col] = val
                tot = np.nansum(list(corr.values()))
                if tot == 0:
                    feat_imp = {}
                        corr[col] = abs(np.corrcoef(dataset[:, i], dataset[:, 0])[0, 1])
                    except Exception:
                        corr[col] = 0.0
                tot = sum(corr.values())
                if tot == 0:
                    feat_imp = {col: 0.0 for col in names[1:]}
                else:
                    feat_imp = {k: (v / tot) * 100 for k, v in corr.items()}

            self.progress.emit(100)
            self.finished.emit(
                means_open, means_close,
                rmse_o, mae_o, mape_o,
                rmse_c, mae_c, mape_c,
                stds, feat_imp
            )

        except Exception as e:
            logger.exception("Training error")
            self.error.emit(str(e))

class TestWorker(QThread):
    finished = pyqtSignal(float, float, float, float, float, float, float, float)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, data, model_type="ensemble", time_steps=None, epochs=None):
        super().__init__()
        self.data = data
        self.model_type = model_type
        self.time_steps = time_steps or tr["time_steps"]
        self.epochs = epochs or tr["default_epochs"]

    def run(self):
        try:
            df = self.data
            dataset = df.values
            names = df.columns.tolist()
            open_idx = names.index("Open") if "Open" in names else 0
            close_idx = names.index("Close")
            scaler = RobustScaler()
            scaled = scaler.fit_transform(dataset)
            self.progress.emit(20)

            # Build sequences for training/testing
            X, yo, yc = [], [], []
            for i in range(self.time_steps, len(scaled)):
                X.append(scaled[i-self.time_steps:i])
                yo.append(scaled[i, open_idx])
                yc.append(scaled[i, close_idx])
            X = np.array(X); yo = np.array(yo); yc = np.array(yc)
            if len(X) < 2:
                self.error.emit("Not enough data for testing.")
                return

            X_train, X_test = X[:-1], X[-1:].reshape(1, self.time_steps, scaled.shape[1])
            yo_train, yo_test = yo[:-1], yo[-1]
            yc_train, yc_test = yc[:-1], yc[-1]

            def build_models(lr=None):
                if self.model_type == "transformer":
                    return [create_transformer_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "lightweight":
                    return [create_lightweight_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "single":
                    return [create_temporal_fusion_model((self.time_steps, scaled.shape[1]), 1, lr)]
                return create_ensemble_model((self.time_steps, scaled.shape[1]), self.model_type, tr.get("ensemble_size", 3), 1, lr)

            models_open = build_models()
            models_close = build_models()
            callbacks = [
                EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"])
            ]
            for m in models_open:
                m.fit(
                    X_train, yo_train,
                    validation_split=tr["val_split"],
                    epochs=self.epochs,
                    batch_size=tr["batch_size"],
                    callbacks=callbacks,
                    verbose=0
                )
            for m in models_close:
                m.fit(
                    X_train, yc_train,
                    validation_split=tr["val_split"],
                    epochs=self.epochs,
                    batch_size=tr["batch_size"],
                    callbacks=callbacks,
                    verbose=0
                )
            self.progress.emit(60)

            pred_o = np.mean([m.predict(X_test)[0, 0] for m in models_open])
            pred_c = np.mean([m.predict(X_test)[0, 0] for m in models_close])
            tmp = np.zeros((1, scaled.shape[1]))
            tmp[0, open_idx] = pred_o
            tmp[0, close_idx] = pred_c
            inv_pred = scaler.inverse_transform(tmp)[0]
            inv_pred_o = inv_pred[open_idx]
            inv_pred_c = inv_pred[close_idx]

            tmp_true = np.zeros_like(tmp)
            tmp_true[0, open_idx] = yo_test
            tmp_true[0, close_idx] = yc_test
            inv_true = scaler.inverse_transform(tmp_true)[0]
            inv_true_o = inv_true[open_idx]
            inv_true_c = inv_true[close_idx]

            ae_o = abs(inv_pred_o - inv_true_o)
            re_o = ae_o / inv_true_o * 100
            ae_c = abs(inv_pred_c - inv_true_c)
            re_c = ae_c / inv_true_c * 100
            self.progress.emit(100)
            self.finished.emit(inv_pred_o, inv_true_o, ae_o, re_o,
                               inv_pred_c, inv_true_c, ae_c, re_c)
        except Exception as e:
            self.error.emit(str(e))
