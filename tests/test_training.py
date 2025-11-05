import os
import sys
import pytest

try:
    import pandas as pd
    import numpy as np
except ModuleNotFoundError:
    pytest.skip("pandas/numpy not installed", allow_module_level=True)

pytest.importorskip('tensorflow')
pytest.importorskip('shap')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data import compute_features
from train import TrainWorker, TestWorker


def build_data():
    data = {
        "Open": np.linspace(1, 100, 80),
        "Close": np.linspace(1, 100, 80),
        "High": np.linspace(1, 100, 80),
        "Low": np.linspace(1, 100, 80),
        "Volume": np.full(80, 100),
    }
    df = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=80))
    return compute_features(df)


def test_training_pipeline_runs():
    df = build_data()
    worker = TrainWorker(df, 1, model_type="lightweight", time_steps=10, epochs=1, seed=1)
    worker.run()

    tester = TestWorker(df, model_type="lightweight", time_steps=10, epochs=1, seed=1)
    tester.run()


def test_training_pipeline_runs_itransformer():
    df = build_data()
    worker = TrainWorker(df, 1, model_type="itransformer", time_steps=10, epochs=1, seed=1)
    worker.run()

    tester = TestWorker(df, model_type="itransformer", time_steps=10, epochs=1, seed=1)
    tester.run()


def test_cv_lr_search_runs():
    df = build_data()
    worker = TrainWorker(
        df,
        1,
        model_type="lightweight",
        time_steps=10,
        epochs=1,
        cross_validate=True,
        tune_trials=2,
        seed=1,
    )
    worker.run()


def test_cv_lr_search_runs_itransformer():
    df = build_data()
    worker = TrainWorker(
        df,
        1,
        model_type="itransformer",
        time_steps=10,
        epochs=1,
        cross_validate=True,
        tune_trials=2,
        seed=1,
    )
    worker.run()
