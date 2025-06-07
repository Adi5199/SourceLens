import numpy as np
import os
import pandas as pd
import tensorflow as tf
from PyQt5.QtCore import QThread, pyqtSignal
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras import Model

import keras_tuner as kt
import shap
import warnings

from models import (
    create_transformer_model,
    create_lightweight_model,
    create_temporal_fusion_model,
    create_ensemble_model,
    create_nbeats_model,
    create_multi_output_model
)
from utils import logger, load_config

# Suppress SHAP warnings about input structure
warnings.filterwarnings(
    "ignore",
    message="The structure of `inputs` doesn't match"
)

config = load_config()
tr = config["training"]

def flatten_preds(pred):
    """Collapse model predictions to a 1D array."""
    arr = np.array(pred)
    if arr.ndim == 3:
        return arr[:, 0, 0]
    if arr.ndim == 2:
        return arr[:, 0]
    return arr.reshape(-1)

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
                 epochs=None, ensemble_size=None,
                 cross_validate=False, tune_trials=0,
                 multi_output=None, seed=None):
        super().__init__()
        self.data = data
        self.forecast_days = forecast_days
        self.model_type = model_type
        self.time_steps = time_steps or tr["time_steps"]
        self.epochs = epochs or tr["default_epochs"]
        self.ensemble_size = ensemble_size or tr.get("ensemble_size", 3)
        self.cross_validate = cross_validate
        self.tune_trials = tune_trials or tr.get("hyperparam_trials", 0)
        self.multi_output = multi_output if multi_output is not None else tr.get("multi_output", False)
        self.seed = seed if seed is not None else tr.get("seed")

    def walk_forward_split(self, X, n_splits=3):
        """Yield train and validation indices for walk-forward CV."""
        step = len(X) // (n_splits + 1)
        for i in range(n_splits):
            train_end = step * (i + 1)
            val_end = train_end + step
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(train_end, min(val_end, len(X)))
            yield train_idx, val_idx

    def cross_validate_lr(self, lr, X, y_o, y_c, scaler, open_idx, close_idx,
                          n_features, build_models, callbacks,
                          base_prog=20, prog_span=10):
        """Return mean MAPE over CV folds for a given learning rate."""
        cv = self.walk_forward_split(X, n_splits=tr.get("cross_val_splits", 3))
        scores = []
        for fold, (tr_idx, va_idx) in enumerate(cv, start=1):
            X_tr, X_va = X[tr_idx], X[va_idx]
            yo_tr, yo_va = y_o[tr_idx], y_o[va_idx]
            yc_tr, yc_va = y_c[tr_idx], y_c[va_idx]
            mo = build_models(lr)
            mc = build_models(lr)
            for m in mo:
                m.fit(
                    X_tr,
                    yo_tr,
                    validation_data=(X_va, yo_va),
                    epochs=self.epochs,
                    batch_size=tr["batch_size"],
                    callbacks=callbacks,
                    verbose=0,
                )
            for m in mc:
                m.fit(
                    X_tr,
                    yc_tr,
                    validation_data=(X_va, yc_va),
                    epochs=self.epochs,
                    batch_size=tr["batch_size"],
                    callbacks=callbacks,
                    verbose=0,
                )
            po = np.mean([flatten_preds(m.predict(X_va)) for m in mo], axis=0)
            pc = np.mean([flatten_preds(m.predict(X_va)) for m in mc], axis=0)
            tmp = np.zeros((len(po), n_features))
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
            n_splits = tr.get("cross_val_splits", 3)
            self.progress.emit(base_prog + int((fold / n_splits) * prog_span))
        return float(np.mean(scores))

    def run(self):
        try:
            if self.seed is not None:
                import random
                random.seed(self.seed)
                np.random.seed(self.seed)
                tf.random.set_seed(self.seed)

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
                if self.multi_output:
                    return create_ensemble_model((self.time_steps, scaled.shape[1]),
                                                 "lightweight", self.ensemble_size, 2, lr) if self.model_type == "ensemble" else [create_multi_output_model((self.time_steps, scaled.shape[1]), lr)]
                if self.model_type == "transformer":
                    return [create_transformer_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "lightweight":
                    return [create_lightweight_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "single":
                    return [create_temporal_fusion_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "nbeats":
                    return [create_nbeats_model((self.time_steps, scaled.shape[1]), 1, lr)]
                # ensemble
                return create_ensemble_model((self.time_steps, scaled.shape[1]), self.model_type, self.ensemble_size, 1, lr)

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"])
            ]

            def save_model_list(models, prefix):
                os.makedirs("saved_models", exist_ok=True)
                for i, m in enumerate(models):
                    path = os.path.join("saved_models", f"{prefix}_{i}.h5")
                    try:
                        m.save(path, include_optimizer=False)
                    except Exception as e:
                        logger.warning(f"Failed to save model {path}: {e}")


            best_lr = config["model_params"]["optimizer"]["learning_rate"]
            if self.cross_validate:
                if self.tune_trials:
                    rng = np.random.default_rng(self.seed)
                    lr_candidates = [float(np.exp(rng.uniform(np.log(1e-4), np.log(5e-3)))) for _ in range(self.tune_trials)]
                else:
                    lr_candidates = [best_lr * 0.1, best_lr, best_lr * 10]
                scores = {}
                span = 20 / len(lr_candidates)
                for idx, lr in enumerate(lr_candidates):
                    base = 20 + int(idx * span)
                    scores[lr] = self.cross_validate_lr(
                        lr,
                        X,
                        y_o,
                        y_c,
                        scaler,
                        open_idx,
                        close_idx,
                        scaled.shape[1],
                        build_models,
                        callbacks,
                        base_prog=base,
                        prog_span=int(span),
                    )
                best_lr = min(scores, key=scores.get)
                self.progress.emit(40)
            elif self.tune_trials:
                def tuner_model_builder(hp):
                    hp_lr = hp.Float("lr", 1e-4, 5e-3, sampling="log")
                    units1 = hp.Int("units1", 32, 256, step=32)
                    units2 = hp.Int("units2", 32, 256, step=32)
                    dropout = hp.Float("dropout", 0.0, 0.5, step=0.1)
                    opt_choice = hp.Choice("optimizer", ["adam", "sgd"])
                    inputs = Input(shape=(self.time_steps, scaled.shape[1]))
                    x = LSTM(units1, return_sequences=True)(inputs)
                    x = Dropout(dropout)(x)
                    x = LSTM(units2)(x)
                    outputs = Dense(1)(x)
                    model = Model(inputs, outputs)
                    opt = Adam(hp_lr) if opt_choice == "adam" else SGD(hp_lr)
                    model.compile(optimizer=opt, loss="mse")
                    return model

                tuner = kt.RandomSearch(
                    tuner_model_builder,
                    objective="val_loss",
                    max_trials=self.tune_trials,
                    overwrite=True,
                    directory="tuner_tmp",
                    project_name="stock_pred",
                )
                tuner.search(X, y_o, validation_split=0.2, epochs=10, verbose=0)
                best_hp = tuner.get_best_hyperparameters(1)[0]
                best_lr = best_hp.get("lr")
                self.progress.emit(40)

            if self.multi_output:
                models = build_models(best_lr)
            else:
                models_open = build_models(best_lr)
                models_close = build_models(best_lr)

            # Split train/val
            split = int(len(X) * tr["train_split"])
            X_train, X_val = X[:split], X[split:]
            yo_train, yo_val = y_o[:split], y_o[split:]
            yc_train, yc_val = y_c[:split], y_c[split:]

            if self.multi_output:
                for m in models:
                    m.fit(
                        X_train,
                        [yo_train, yc_train],
                        validation_data=(X_val, [yo_val, yc_val]),
                        epochs=self.epochs,
                        batch_size=tr["batch_size"],
                        callbacks=callbacks,
                        verbose=0,
                    )
                self.progress.emit(70)
            else:
                for m in models_open:
                    m.fit(X_train, yo_train, validation_data=(X_val, yo_val),
                          epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
                self.progress.emit(50)
                for m in models_close:
                    m.fit(X_train, yc_train, validation_data=(X_val, yc_val),
                          epochs=self.epochs, batch_size=tr["batch_size"], callbacks=callbacks, verbose=0)
                self.progress.emit(70)

            # Persist models
            if self.multi_output:
                save_model_list(models, "multi")
            else:
                save_model_list(models_open, "open")
                save_model_list(models_close, "close")

            # Validation predictions and inverse transform
            if self.multi_output:
                preds = [m.predict(X_val) for m in models]
                po_val = np.mean([flatten_preds(p[0]) for p in preds], axis=0)
                pc_val = np.mean([flatten_preds(p[1]) for p in preds], axis=0)
            else:
                po_val = np.mean([flatten_preds(m.predict(X_val)) for m in models_open], axis=0)
                pc_val = np.mean([flatten_preds(m.predict(X_val)) for m in models_close], axis=0)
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
                if self.multi_output:
                    preds = [m.predict(seq) for m in models]
                    fo = np.mean([flatten_preds(p[0])[0] for p in preds])
                    fc = np.mean([flatten_preds(p[1])[0] for p in preds])
                else:
                    fo = np.mean([flatten_preds(m.predict(seq))[0] for m in models_open])
                    fc = np.mean([flatten_preds(m.predict(seq))[0] for m in models_close])
                fut.append((fo, fc))
                newrow = seq[0, -1].copy()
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
                model_for_shap = models[0] if self.multi_output else models_open[0]
                expl = shap.GradientExplainer(model_for_shap, bg)
                sv = expl.shap_values(X_val[:50])
                if isinstance(sv, list):
                    sv = sv[0]
                imp = np.abs(sv).mean((0,1))
                tot = imp.sum()
                feat_imp = {names[i]: (imp[i]/tot)*100 for i in range(len(names))}
            except Exception as e:
                logger.warning(
                    f"SHAP failed ({e}); falling back to correlations"
                )
                corr = {}
                target_col = open_idx if 0 <= open_idx < dataset.shape[1] else 0
                for i, col in enumerate(names[1:], start=1):
                    try:
                        val = abs(
                            np.corrcoef(dataset[:, i], dataset[:, target_col])[0, 1]
                        )
                        if np.isnan(val):
                            val = 0.0
                    except Exception:
                        val = 0.0
                    corr[col] = val

                tot = np.nansum(list(corr.values()))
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

    def __init__(self, data, model_type="ensemble", time_steps=None, epochs=None, multi_output=None, seed=None):
        super().__init__()
        self.data = data
        self.model_type = model_type
        self.time_steps = time_steps or tr["time_steps"]
        self.epochs = epochs or tr["default_epochs"]
        self.multi_output = multi_output if multi_output is not None else tr.get("multi_output", False)
        self.seed = seed if seed is not None else tr.get("seed")

    def run(self):
        try:
            if self.seed is not None:
                import random
                random.seed(self.seed)
                np.random.seed(self.seed)
                tf.random.set_seed(self.seed)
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
                if self.multi_output:
                    return create_ensemble_model((self.time_steps, scaled.shape[1]),
                                                 "lightweight", tr.get("ensemble_size", 3), 2, lr) if self.model_type == "ensemble" else [create_multi_output_model((self.time_steps, scaled.shape[1]), lr)]
                if self.model_type == "transformer":
                    return [create_transformer_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "lightweight":
                    return [create_lightweight_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "single":
                    return [create_temporal_fusion_model((self.time_steps, scaled.shape[1]), 1, lr)]
                if self.model_type == "nbeats":
                    return [create_nbeats_model((self.time_steps, scaled.shape[1]), 1, lr)]
                return create_ensemble_model((self.time_steps, scaled.shape[1]), self.model_type, tr.get("ensemble_size", 3), 1, lr)

            if self.multi_output:
                models = build_models()
            else:
                models_open = build_models()
                models_close = build_models()
            callbacks = [
                EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"])
            ]
            if self.multi_output:
                for m in models:
                    m.fit(
                        X_train,
                        [yo_train, yc_train],
                        validation_split=tr["val_split"],
                        epochs=self.epochs,
                        batch_size=tr["batch_size"],
                        callbacks=callbacks,
                        verbose=0,
                    )
            else:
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

            if self.multi_output:
                preds = [m.predict(X_test) for m in models]
                pred_o = np.mean([flatten_preds(p[0])[0] for p in preds])
                pred_c = np.mean([flatten_preds(p[1])[0] for p in preds])
            else:
                pred_o = np.mean([flatten_preds(m.predict(X_test))[0] for m in models_open])
                pred_c = np.mean([flatten_preds(m.predict(X_test))[0] for m in models_close])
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


def monitor_saved_models(data: pd.DataFrame, time_steps: int = tr["time_steps"]):
    """Load saved models and evaluate on new data."""
    from pathlib import Path
    scaler = RobustScaler()
    scaled = scaler.fit_transform(data.values)
    X = []
    for i in range(time_steps, len(scaled)):
        X.append(scaled[i-time_steps:i])
    X = np.array(X)
    results = {}
    for path in Path("saved_models").glob("*.h5"):
        try:
            model = tf.keras.models.load_model(path)
            pred = model.predict(X)
            results[path.name] = float(np.mean(flatten_preds(pred)))
        except Exception as e:
            logger.warning(f"Failed to evaluate {path}: {e}")
    return results
