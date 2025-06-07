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
    w.cv_checkbox.setChecked(True)
    w.tune_spin.setValue(5)
    with patch('ui.TrainWorker') as Mock:
        w.train_model()
        args, kwargs = Mock.call_args
        assert kwargs['cross_validate'] is True
        assert kwargs['tune_trials'] == 5
