import os
import sys
import pytest
from unittest.mock import patch

try:
    from PyQt5.QtWidgets import QApplication
except ModuleNotFoundError:
    pytest.skip("PyQt5 not installed", allow_module_level=True)

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from ui import MainWindow
import pandas as pd
import numpy as np
from utils import colors


def test_train_worker_receives_params():
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    # minimal data
    data = {
        "Open": list(range(1,61)),
        "Close": list(range(1,61)),
        "High": list(range(1,61)),
        "Low": list(range(1,61)),
        "Volume": [100]*60,
    }
    w.data = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=60))
    w.forecast_edit.setText("1")
    w.cv_checkbox.setChecked(True)
    w.tune_spin.setValue(5)
    with patch('ui.TrainWorker') as Mock:
        with patch.dict('sys.modules', {'train': type('obj', (), {'TrainWorker': Mock})}):
            w.train_model()
            args, kwargs = Mock.call_args
            assert kwargs['cross_validate'] is True
            assert kwargs['tune_trials'] == 5


def test_on_train_finished_plots_predictions():
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    data = {
        "Open": list(range(1, 11)),
        "Close": list(range(1, 11)),
        "High": list(range(1, 11)),
        "Low": list(range(1, 11)),
        "Volume": [100] * 10,
    }
    w.data = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=10))
    preds_o = np.array([11, 12, 13])
    preds_c = np.array([14, 15, 16])
    w.on_train_finished(preds_o, preds_c, 0, 0, 0, 0, 0, 0, None, {})
    assert np.array_equal(w.preds_open, preds_o)
    assert np.array_equal(w.preds_close, preds_c)
    last = w.data.index[-1]
    fdates = [last + pd.Timedelta(days=i + 1) for i in range(len(preds_o))]
    open_line = next(t for t in w.price_plot.data if t.name == "Pred Open")
    assert open_line.x[-1] == fdates[-1]
    assert open_line.line.color == colors["prediction_line"]
    assert open_line.line.width >= 2
