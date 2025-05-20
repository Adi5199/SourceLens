import sys
import datetime as dt
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QMessageBox,
    QComboBox, QProgressBar, QTabWidget, QSlider, QCheckBox
)
from PyQt5.QtCore import Qt
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from utils import colors, stylize, load_config
from data import FetchWorker
from train import TrainWorker, TestWorker

config = load_config()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Stock Prediction App")
        self.resize(1100, 800)
        self.data = None
        self.predictions = None
        self.uncertainty = None
        self.feature_importance = None
        self.trained_model = None
        self._init_ui()

    def _init_ui(self):
        self.setStyleSheet(f"""
QMainWindow, QWidget {{ background-color: {colors['bg']}; color: {colors['fg']}; }}
QPushButton {{ background-color: {colors['button_fetch_bg']}; color: {colors['fg']}; padding:8px; border:none; border-radius:4px; }}
QPushButton:hover {{ background-color: #4F8EF7; }}
QLineEdit, QTextEdit, QComboBox {{ background-color: #374151; color: {colors['fg']}; padding:6px; border-radius:4px; border:1px solid #4B5563; }}
QProgressBar {{ background-color: #374151; border-radius:4px; border:1px solid #4B5563; text-align:center; }}
QProgressBar::chunk {{ background-color: {colors['button_fetch_bg']}; border-radius:3px; }}
        """)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        header = QLabel("Advanced Stock Prediction App")
        header.setStyleSheet(f"font-size:24pt; font-weight:bold; color:{colors['header_fg']}; padding:10px;")
        layout.addWidget(header)

        # Inputs
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Ticker:"))
        self.ticker_edit = QLineEdit("RELIANCE.NS")
        row1.addWidget(self.ticker_edit)
        row1.addWidget(QLabel("Period:"))
        self.period_combo = QComboBox()
        self.period_combo.addItems(["1mo","3mo","6mo","1y","2y","5y","10y","max"])
        self.period_combo.setCurrentText("1y")
        row1.addWidget(self.period_combo)
        row1.addWidget(QLabel("Forecast Days:"))
        self.forecast_edit = QLineEdit("30")
        row1.addWidget(self.forecast_edit)
        layout.addLayout(row1)

        # Advanced
        row2 = QHBoxLayout()
        self.market_checkbox = QCheckBox("Include Market Data")
        self.market_checkbox.setChecked(True)
        row2.addWidget(self.market_checkbox)
        row2.addWidget(QLabel("Model Type:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "Ensemble (Recommended)",
            "Single Model",
            "Lightweight",
            "Transformer"
        ])
        row2.addWidget(self.model_combo)
        row2.addWidget(QLabel("Epochs:"))
        self.epochs_slider = QSlider(Qt.Horizontal)
        self.epochs_slider.setMinimum(10)
        self.epochs_slider.setMaximum(100)
        self.epochs_slider.setValue(config["training"]["default_epochs"])
        self.epochs_slider.setTickInterval(10)
        self.epochs_label = QLabel(str(config["training"]["default_epochs"]))
        self.epochs_slider.valueChanged.connect(lambda v: self.epochs_label.setText(str(v)))
        row2.addWidget(self.epochs_slider)
        row2.addWidget(self.epochs_label)
        layout.addLayout(row2)

        # Buttons
        btns = QHBoxLayout()
        self.fetch_button = QPushButton("Fetch Data")
        self.train_button = QPushButton("Train & Predict")
        self.train_button.setEnabled(False)
        self.test_button = QPushButton("Test Accuracy")
        self.test_button.setEnabled(False)
        self.reset_button = QPushButton("Reset")
        btns.addWidget(self.fetch_button)
        btns.addWidget(self.train_button)
        btns.addWidget(self.test_button)
        btns.addWidget(self.reset_button)
        layout.addLayout(btns)

        # Progress & status
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setFixedHeight(100)
        layout.addWidget(self.status_text)

        # Tabs
        self.tabs = QTabWidget()
        # Price
        self.price_figure = plt.figure(figsize=(10,6))
        self.price_canvas = FigureCanvas(self.price_figure)
        ptab = QWidget(); QVBoxLayout(ptab).addWidget(self.price_canvas)
        self.tabs.addTab(ptab, "Price Prediction")
        # Tech
        self.tech_figure = plt.figure(figsize=(10,6))
        self.tech_canvas = FigureCanvas(self.tech_figure)
        ttab = QWidget(); QVBoxLayout(ttab).addWidget(self.tech_canvas)
        self.tabs.addTab(ttab, "Technical Indicators")
        # Features
        self.feature_figure = plt.figure(figsize=(10,6))
        self.feature_canvas = FigureCanvas(self.feature_figure)
        ftab = QWidget(); QVBoxLayout(ftab).addWidget(self.feature_canvas)
        self.tabs.addTab(ftab, "Feature Importance")
        layout.addWidget(self.tabs)

        # Connections
        self.fetch_button.clicked.connect(self.fetch_data)
        self.train_button.clicked.connect(self.train_model)
        self.reset_button.clicked.connect(self.reset)
        self.test_button.clicked.connect(self.test_accuracy)

    def fetch_data(self):
        ticker = self.ticker_edit.text().strip()
        if not ticker:
            QMessageBox.warning(self, "Input Error", "Enter a ticker.")
            return
        period = self.period_combo.currentText()
        self.fetch_button.setEnabled(False)
        self.train_button.setEnabled(False)
        self.test_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_text.setText(f"Fetching {ticker} for {period}...")
        self.fetch_worker = FetchWorker(ticker, period, self.market_checkbox.isChecked())
        self.fetch_worker.progress.connect(self.progress_bar.setValue)
        self.fetch_worker.finished.connect(self.on_fetch_finished)
        self.fetch_worker.error.connect(self.on_error)
        self.fetch_worker.start()

    def on_fetch_finished(self, data):
        self.data = data
        self.status_text.append(f"Fetched {len(data)} rows.")
        self.plot_historical_data()
        self.fetch_button.setEnabled(True)
        self.train_button.setEnabled(True)
        self.test_button.setEnabled(True)

    def plot_historical_data(self):
        if self.data is None: return
        self.price_figure.clear()
        ax1 = self.price_figure.add_subplot(211); stylize(ax1)
        ax1.plot(self.data.index, self.data['Close'], color=colors['historical_line'])
        ax1.set_title("Close Price")
        ax2 = self.price_figure.add_subplot(212, sharex=ax1); stylize(ax2)
        cols = [colors['profit_positive'] if i==0 or self.data['Close'].iat[i]>self.data['Close'].iat[i-1] else colors['profit_negative'] for i in range(len(self.data))]
        ax2.bar(self.data.index, self.data['Volume'], color=cols, alpha=0.7)
        self.price_canvas.draw()

    def train_model(self):
        if self.data is None:
            QMessageBox.warning(self, "No Data", "Fetch first.")
            return
        days = int(self.forecast_edit.text())
        mtext = self.model_combo.currentText()
        if "Single" in mtext: mtype="single"
        elif "Lightweight" in mtext: mtype="lightweight"
        elif "Transformer" in mtext: mtype="transformer"
        else: mtype="ensemble"
        epochs = self.epochs_slider.value()
        self.train_button.setEnabled(False); self.fetch_button.setEnabled(False); self.test_button.setEnabled(False)
        self.progress_bar.setValue(0); self.status_text.setText("Training...")
        self.train_worker = TrainWorker(self.data, days, model_type=mtype, time_steps=config["training"]["time_steps"], epochs=epochs)
        self.train_worker.progress.connect(self.progress_bar.setValue)
        self.train_worker.finished.connect(self.on_train_finished)
        self.train_worker.error.connect(self.on_error)
        self.train_worker.start()

    def on_train_finished(self, preds, rmse, mae, mape, uncert, feat_imp):
        self.predictions = preds; self.uncertainty = uncert; self.feature_importance = feat_imp
        self.status_text.append(f"Done. RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")
        if len(preds)>0:
            self.status_text.append(f"Next day forecast: {preds[0]:.2f}")
        self.plot_predictions()
        self.plot_feature_importance()
        self.train_button.setEnabled(True); self.fetch_button.setEnabled(True); self.test_button.setEnabled(True)

    def plot_predictions(self):
        if self.data is None or self.predictions is None: return
        self.price_figure.clear()
        ax = self.price_figure.add_subplot(111); stylize(ax)
        hist = self.data['Close'].values[-config["training"]["time_steps"]:]; dates=self.data.index[-config["training"]["time_steps"]:]
        ax.plot(dates, hist, label="History", color=colors['historical_line'])
        last=self.data.index[-1]
        fdates=[last+dt.timedelta(days=i+1) for i in range(len(self.predictions))]
        ax.plot(fdates, self.predictions, label="Prediction", color=colors['prediction_line'])
        ax.legend(); self.price_canvas.draw()

    def plot_feature_importance(self):
        if not getattr(self, 'feature_importance', None): return
        self.feature_figure.clear()
        ax=self.feature_figure.add_subplot(111); stylize(ax)
        items=sorted(self.feature_importance.items(), key=lambda x:-x[1])[:10]
        labels,vals=zip(*items); y=np.arange(len(labels))
        ax.barh(y,vals); ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
        self.feature_canvas.draw()

    def test_accuracy(self):
        if self.data is None:
            QMessageBox.warning(self, "No Data", "Fetch first.")
            return
        self.test_button.setEnabled(False); self.status_text.setText("Testing...")
        mtext=self.model_combo.currentText()
        if "Single" in mtext: mtype="single"
        elif "Lightweight" in mtext: mtype="lightweight"
        elif "Transformer" in mtext: mtype="transformer"
        else: mtype="ensemble"
        self.test_worker=TestWorker(self.data, model_type=mtype, time_steps=config["training"]["time_steps"], epochs=config["training"]["default_epochs"])
        self.test_worker.progress.connect(self.progress_bar.setValue)
        self.test_worker.finished.connect(self.on_test_finished)
        self.test_worker.error.connect(self.on_error)
        self.test_worker.start()

    def on_test_finished(self, pred, act, ae, re):
        txt=f"Pred={pred:.2f}, Act={act:.2f}, Err={ae:.2f} ({re:.2f}%)"
        self.status_text.setText(txt)
        lvl="Excellent" if re<1 else "Very Good" if re<2 else "Good" if re<5 else "Fair" if re<10 else "Poor"
        QMessageBox.information(self, "Test Results", f"{lvl}\\n\\n{txt}")
        self.test_button.setEnabled(True)

    def reset(self):
        self.data=None; self.predictions=None; self.feature_importance=None
        for fig,canv in [(self.price_figure,self.price_canvas),(self.tech_figure,self.tech_canvas),(self.feature_figure,self.feature_canvas)]:
            fig.clear(); canv.draw()
        self.train_button.setEnabled(False); self.test_button.setEnabled(False)
        self.progress_bar.setValue(0); self.status_text.setText("Reset.")

    def on_error(self,msg):
        self.status_text.setText(f"Error: {msg}")
        QMessageBox.critical(self,"Error",msg)
        self.fetch_button.setEnabled(True)
        self.train_button.setEnabled(self.data is not None)
        self.test_button.setEnabled(self.data is not None)

if __name__=="__main__":
    app=QApplication(sys.argv)
    w=MainWindow()
    w.show()
    sys.exit(app.exec_())
