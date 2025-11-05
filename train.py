import numpy as np
import os
import pandas as pd
import tensorflow as tf
from PyQt5.QtCore import QThread, pyqtSignal
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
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
    create_multi_output_model,
    create_itransformer_model,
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


class ProgressCallback(tf.keras.callbacks.Callback):
    """Keras callback that emits progress percentages."""

    def __init__(self, signal, start=0, span=10):
        super().__init__()
        self.signal = signal
        self.start = start
        self.span = span

    def on_epoch_end(self, epoch, logs=None):
        total = self.params.get("epochs", 1)
        pct = self.start + int(((epoch + 1) / total) * self.span)
        if pct > 99:
            pct = 99
        self.signal.emit(pct)


def walk_forward_split(X, n_splits=3):
    """Yield train and validation indices for walk-forward CV."""
    step = len(X) // (n_splits + 1)
    for i in range(n_splits):
        train_end = step * (i + 1)
        val_end = train_end + step
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, min(val_end, len(X)))
        yield train_idx, val_idx


def train_models(data, model_type="ensemble", time_steps=None, epochs=None,
                 ensemble_size=None, cross_validate=False, tune_trials=0,
                 multi_output=None, seed=None, progress=None):
    """Build and fit models using the standard pipeline."""
    time_steps = time_steps or tr["time_steps"]
    epochs = epochs or tr["default_epochs"]
    ensemble_size = ensemble_size or tr.get("ensemble_size", 3)
    multi_output = multi_output if multi_output is not None else tr.get("multi_output", False)
    if seed is None:
        seed = tr.get("seed")
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

    df = data
    dataset = df.values
    names = df.columns.tolist()
    scaler = RobustScaler()
    scaled = scaler.fit_transform(dataset)
    if progress:
        progress(10)

    open_idx = names.index("Open") if "Open" in names else 0
    close_idx = names.index("Close")

    X = []
    y_o = []
    y_c = []
    for i in range(time_steps, len(scaled)):
        X.append(scaled[i - time_steps:i])
        y_o.append(scaled[i, open_idx])
        y_c.append(scaled[i, close_idx])
    X = np.array(X)
    y_o = np.array(y_o)
    y_c = np.array(y_c)
    if progress:
        progress(20)

    def build_models(lr=None):
        if multi_output:
            return create_ensemble_model((time_steps, scaled.shape[1]),
                                         "lightweight", ensemble_size, 2, lr) if model_type == "ensemble" else [create_multi_output_model((time_steps, scaled.shape[1]), lr)]
        if model_type == "transformer":
            return [create_transformer_model((time_steps, scaled.shape[1]), 1, lr)]
        if model_type == "itransformer":
            return [create_itransformer_model((time_steps, scaled.shape[1]), 1, lr)]
        if model_type == "lightweight":
            return [create_lightweight_model((time_steps, scaled.shape[1]), 1, lr)]
        if model_type == "single":
            return [create_temporal_fusion_model((time_steps, scaled.shape[1]), 1, lr)]
        if model_type == "nbeats":
            return [create_nbeats_model((time_steps, scaled.shape[1]), 1, lr)]
        return create_ensemble_model((time_steps, scaled.shape[1]), model_type, ensemble_size, 1, lr)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=tr["patience_early_stopping"], restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=tr["factor_reduce_lr"], patience=tr["patience_reduce_lr"], min_lr=tr["min_lr"]),
    ]

    best_lr = config["model_params"]["optimizer"]["learning_rate"]
    if cross_validate:
        if tune_trials:
            rng = np.random.default_rng(seed)
            lr_candidates = [float(np.exp(rng.uniform(np.log(1e-4), np.log(5e-3)))) for _ in range(tune_trials)]
        else:
            lr_candidates = [best_lr * 0.1, best_lr, best_lr * 10]
        scores = {}
        span = 20 / len(lr_candidates)
        n_splits = tr.get("cross_val_splits", 3)
        for idx, lr in enumerate(lr_candidates):
            base = 20 + int(idx * span)
            scores_for_lr = []
            for fold, (tr_idx, va_idx) in enumerate(walk_forward_split(X, n_splits), start=1):
                X_tr, X_va = X[tr_idx], X[va_idx]
                yo_tr, yo_va = y_o[tr_idx], y_o[va_idx]
                yc_tr, yc_va = y_c[tr_idx], y_c[va_idx]
                prog_cb = ProgressCallback(progress, start=base + int((fold - 1)/n_splits*span), span=int(span/n_splits)) if progress else None
                mo = build_models(lr)
                mc = build_models(lr)
                for m in mo:
                    m.fit(X_tr, yo_tr, validation_data=(X_va, yo_va), epochs=epochs, batch_size=tr["batch_size"], callbacks=callbacks + ([prog_cb] if prog_cb else []), verbose=0)
                for m in mc:
                    m.fit(X_tr, yc_tr, validation_data=(X_va, yc_va), epochs=epochs, batch_size=tr["batch_size"], callbacks=callbacks + ([prog_cb] if prog_cb else []), verbose=0)
                po = np.mean([flatten_preds(m.predict(X_va)) for m in mo], axis=0)
                pc = np.mean([flatten_preds(m.predict(X_va)) for m in mc], axis=0)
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
                scores_for_lr.append((mape_o + mape_c) / 2)
                if progress:
                    progress(base + int((fold / n_splits) * span))
            scores[lr] = float(np.mean(scores_for_lr))
        best_lr = min(scores, key=scores.get)
        if progress:
            progress(40)
    elif tune_trials:
        def tuner_model_builder(hp):
            hp_lr = hp.Float("lr", 1e-4, 5e-3, sampling="log")
            if model_type == "itransformer":
                return create_itransformer_model((time_steps, scaled.shape[1]), 1, hp_lr)
            units1 = hp.Int("units1", 32, 256, step=32)
            units2 = hp.Int("units2", 32, 256, step=32)
            dropout = hp.Float("dropout", 0.0, 0.5, step=0.1)
            opt_choice = hp.Choice("optimizer", ["adam", "sgd"])
            inputs = Input(shape=(time_steps, scaled.shape[1]))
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
            max_trials=tune_trials,
            overwrite=True,
            directory="tuner_tmp",
            project_name="stock_pred",
        )
        tuner.search(X, y_o, validation_split=0.2, epochs=10, verbose=0)
        best_hp = tuner.get_best_hyperparameters(1)[0]
        best_lr = best_hp.get("lr")
        if progress:
            progress(40)

    if multi_output:
        models = build_models(best_lr)
    else:
        models_open = build_models(best_lr)
        models_close = build_models(best_lr)

    split = int(len(X) * tr["train_split"])
    X_train, X_val = X[:split], X[split:]
    yo_train, yo_val = y_o[:split], y_o[split:]
    yc_train, yc_val = y_c[:split], y_c[split:]

    prog_cb = ProgressCallback(progress, start=40, span=30) if progress else None

    if multi_output:
        for m in models:
            m.fit(
                X_train,
                [yo_train, yc_train],
                validation_data=(X_val, [yo_val, yc_val]),
                epochs=epochs,
                batch_size=tr["batch_size"],
                callbacks=callbacks + ([prog_cb] if prog_cb else []),
                verbose=0,
            )
    else:
        for m in models_open:
            m.fit(
                X_train,
                yo_train,
                validation_data=(X_val, yo_val),
                epochs=epochs,
                batch_size=tr["batch_size"],
                callbacks=callbacks + ([prog_cb] if prog_cb else []),
                verbose=0,
            )
        for m in models_close:
            m.fit(
                X_train,
                yc_train,
                validation_data=(X_val, yc_val),
                epochs=epochs,
                batch_size=tr["batch_size"],
                callbacks=callbacks + ([prog_cb] if prog_cb else []),
                verbose=0,
            )
    if progress:
        progress(70)

    return {
        "models": models if multi_output else None,
        "models_open": None if multi_output else models_open,
        "models_close": None if multi_output else models_close,
        "scaler": scaler,
        "open_idx": open_idx,
        "close_idx": close_idx,
        "names": names,
        "X": X,
        "y_o": y_o,
        "y_c": y_c,
        "scaled": scaled,
    }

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


    def run(self):
        try:
            result = train_models(
                self.data,
                model_type=self.model_type,
                time_steps=self.time_steps,
                epochs=self.epochs,
                ensemble_size=self.ensemble_size,
                cross_validate=self.cross_validate,
                tune_trials=self.tune_trials,
                multi_output=self.multi_output,
                seed=self.seed,
                progress=self.progress.emit,
            )

            scaled = result["scaled"]
            open_idx = result["open_idx"]
            close_idx = result["close_idx"]
            names = result["names"]
            X = result["X"]
            y_o = result["y_o"]
            y_c = result["y_c"]
            scaler = result["scaler"]

            dataset = self.data.values
            split = int(len(X) * tr["train_split"])
            X_train, X_val = X[:split], X[split:]
            yo_val = y_o[split:]
            yc_val = y_c[split:]

            if self.multi_output:
                models = result["models"]
            else:
                models_open = result["models_open"]
                models_close = result["models_close"]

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
        self.cross_validate = False
        self.tune_trials = 0

    def run(self):
        try:
            train_df = self.data.iloc[:-1]
            result = train_models(
                train_df,
                model_type=self.model_type,
                time_steps=self.time_steps,
                epochs=self.epochs,
                ensemble_size=tr.get("ensemble_size", 3),
                cross_validate=self.cross_validate,
                tune_trials=self.tune_trials,
                multi_output=self.multi_output,
                seed=self.seed,
                progress=self.progress.emit,
            )

            scaler = result["scaler"]
            open_idx = result["open_idx"]
            close_idx = result["close_idx"]

            scaled_all = scaler.transform(self.data.values)
            X_all = []
            for i in range(self.time_steps, len(scaled_all)):
                X_all.append(scaled_all[i-self.time_steps:i])
            X_all = np.array(X_all)
            X_test = X_all[-1:].reshape(1, self.time_steps, scaled_all.shape[1])
            yo_test = scaled_all[-1, open_idx]
            yc_test = scaled_all[-1, close_idx]

            if self.multi_output:
                models = result["models"]
                preds = [m.predict(X_test) for m in models]
                pred_o = np.mean([flatten_preds(p[0])[0] for p in preds])
                pred_c = np.mean([flatten_preds(p[1])[0] for p in preds])
            else:
                models_open = result["models_open"]
                models_close = result["models_close"]
                pred_o = np.mean([flatten_preds(m.predict(X_test))[0] for m in models_open])
                pred_c = np.mean([flatten_preds(m.predict(X_test))[0] for m in models_close])

            tmp = np.zeros((1, scaled_all.shape[1]))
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
