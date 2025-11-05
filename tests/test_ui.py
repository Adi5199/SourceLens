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


def test_train_worker_receives_params():
    QApplication.instance() or QApplication([])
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
    w.cv_checkbox.setChecked(True)
    w.tune_spin.setValue(5)
    with patch('ui.TrainWorker') as Mock:
        w.train_model()
        args, kwargs = Mock.call_args
        assert kwargs['cross_validate'] is True
        assert kwargs['tune_trials'] == 5


def test_run_strategy_missing_vectorbt(monkeypatch):
    QApplication.instance() or QApplication([])
    w = MainWindow()
    df = pd.DataFrame({'Close': [1, 2, 3], 'Open': [1, 2, 3], 'High': [1,2,3], 'Low':[1,2,3], 'Volume':[10,10,10]}, index=pd.date_range('2020-01-01', periods=3))
    w.data = df
    w.preds_close = [1]
    with patch.dict('sys.modules', {'vectorbt': None}):
        with patch('PyQt5.QtWidgets.QMessageBox.warning') as warn:
            w.run_strategy()
            warn.assert_called_once()


def test_model_combo_has_itransformer():
    QApplication.instance() or QApplication([])
    w = MainWindow()
    options = [w.model_combo.itemText(i) for i in range(w.model_combo.count())]
    assert "iTransformer" in options
