import sys
import datetime as dt
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QPlainTextEdit, QMessageBox,
    QComboBox, QProgressBar, QTabWidget, QSlider, QCheckBox, QStatusBar,
    QFileDialog, QGraphicsDropShadowEffect, QSpinBox
)
from PyQt5.QtGui import QColor
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtWebEngineWidgets import QWebEngineView
import matplotlib.pyplot as plt
plt.style.use("dark_background")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from utils import colors, stylize, load_config
from data import FetchWorker
from train import TrainWorker, TestWorker

config = load_config()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._create_menu()
        self.status = QStatusBar(); self.setStatusBar(self.status)
        self.setWindowTitle("Advanced Stock Prediction App")
        self.resize(1100, 800)

        # Apply stylesheet if available
        try:
            with open("style.qss") as fh:
                self.setStyleSheet(fh.read())
        except FileNotFoundError:
            pass

        # State
        self.data = None
        self.preds_open = None
        self.preds_close = None
        self.feature_importance = None
        self._effects = {}

        self._init_ui()

    def _apply_shadow(self, widget):
        effect = QGraphicsDropShadowEffect(
            blurRadius=8, xOffset=0, yOffset=2, color=QColor(0, 0, 0, 150)
        )
        widget.setGraphicsEffect(effect)
        self._effects[widget] = effect
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.EnabledChange and obj in self._effects:
            self._effects[obj].setEnabled(obj.isEnabled())
        return super().eventFilter(obj, event)

    def _create_menu(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("File")
        file_menu.addAction("Export Chart...", self.export_chart)
        file_menu.addAction("Exit", self.close)
        help_menu = menu.addMenu("Help")
        help_menu.addAction("About")

    def _init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        layout = QVBoxLayout(central, spacing=12)
        layout.setContentsMargins(16,16,16,16)
        header = QLabel("Advanced Stock Prediction App")
        header.setStyleSheet(f"font-size:24pt; font-weight:bold; color:{colors['header_fg']};")
        layout.addWidget(header)

        # Input
        row1 = QHBoxLayout()
        self.ticker_edit = QLineEdit(); self.ticker_edit.setPlaceholderText("Ticker, e.g. AAPL")
        row1.addWidget(QLabel("Ticker:")); row1.addWidget(self.ticker_edit)
        self.period_combo = QComboBox(); self.period_combo.addItems(["1mo","3mo","6mo","1y","2y","5y","10y","max"])
        self.period_combo.setToolTip("Historical lookback period")
        row1.addWidget(QLabel("Period:")); row1.addWidget(self.period_combo)
        self.forecast_edit = QLineEdit(); self.forecast_edit.setPlaceholderText("30")
        row1.addWidget(QLabel("Forecast Days:")); row1.addWidget(self.forecast_edit)
        layout.addLayout(row1)

        # Options
        row2 = QHBoxLayout()
        self.market_checkbox = QCheckBox("Include Market Data")
        self.market_checkbox.setToolTip("Adds market indices as features")
        row2.addWidget(self.market_checkbox)
        self.model_combo = QComboBox(); self.model_combo.addItems(["Ensemble","Single","Lightweight","Transformer","iTransformer","NBeats"])
        self.model_combo.setToolTip("Model architecture")
        row2.addWidget(QLabel("Model:")); row2.addWidget(self.model_combo)
        self.epochs_slider = QSlider(Qt.Horizontal); self.epochs_slider.setMinimum(10); self.epochs_slider.setMaximum(100)
        self.epochs_slider.setValue(config["training"]["default_epochs"]); self.epochs_label = QLabel(str(config["training"]["default_epochs"]))
        self.epochs_slider.valueChanged.connect(lambda v: self.epochs_label.setText(str(v)))
        row2.addWidget(QLabel("Epochs:")); row2.addWidget(self.epochs_slider); row2.addWidget(self.epochs_label)
        self.cv_checkbox = QCheckBox("Cross-Validate")
        row2.addWidget(self.cv_checkbox)
        self.tune_spin = QSpinBox(); self.tune_spin.setMinimum(0); self.tune_spin.setMaximum(50)
        self.tune_spin.setValue(config["training"].get("hyperparam_trials", 0))
        row2.addWidget(QLabel("Tune Trials:")); row2.addWidget(self.tune_spin)
        layout.addLayout(row2)

        # Indicator selection
        row3 = QHBoxLayout()
        self.indicator_checks = {
            "Bollinger": QCheckBox("Bollinger"),
            "MACD": QCheckBox("MACD"),
            "ADX": QCheckBox("ADX"),
            "CCI": QCheckBox("CCI"),
        }
        for cb in self.indicator_checks.values():
            row3.addWidget(cb)
        layout.addLayout(row3)

        # Strategy selection
        strat_row = QHBoxLayout()
        self.strategy_combo = QComboBox()
        self.strategy_combo.addItems([
            "Trend Following",
            "Mean Reversion",
            "Momentum",
            "Volatility Breakout",
        ])
        self.run_strat_button = QPushButton("Run Strategy")
        self.run_strat_button.setEnabled(False)
        self._apply_shadow(self.run_strat_button)
        strat_row.addWidget(QLabel("Strategy:"))
        strat_row.addWidget(self.strategy_combo)
        strat_row.addWidget(self.run_strat_button)
        layout.addLayout(strat_row)

        # Buttons
        btns = QHBoxLayout()
        self.fetch_button = QPushButton("Fetch Data")
        self._apply_shadow(self.fetch_button)
        self.train_button = QPushButton("Train & Predict"); self.train_button.setEnabled(False)
        self._apply_shadow(self.train_button)
        self.test_button = QPushButton("Test Accuracy"); self.test_button.setEnabled(False)
        self._apply_shadow(self.test_button)
        self.reset_button = QPushButton("Reset")
        self._apply_shadow(self.reset_button)
        btns.addWidget(self.fetch_button); btns.addWidget(self.train_button)
        btns.addWidget(self.test_button); btns.addWidget(self.reset_button)
        layout.addLayout(btns)

        # Status
        self.progress_bar = QProgressBar(); layout.addWidget(self.progress_bar)
        self.status_text = QPlainTextEdit(); self.status_text.setReadOnly(True); self.status_text.setFixedHeight(80)
        layout.addWidget(self.status_text)

        # Tabs
        self.tabs = QTabWidget()
        # Price tab with Plotly
        self.price_plot = go.Figure()
        self.price_view = QWebEngineView()
        price_tab = QWidget(); pl = QVBoxLayout(price_tab)
        pl.addWidget(self.price_view)
        self.tabs.addTab(price_tab, "Price")
        # Tech tab now uses Plotly for interactivity
        self.ind_plot = go.Figure()
        self.ind_view = QWebEngineView()
        tech_tab = QWidget(); QVBoxLayout(tech_tab).addWidget(self.ind_view)
        self.tabs.addTab(tech_tab, "Indicators")
        # Feature tab
        self.feat_fig = plt.figure(figsize=(10,6), facecolor=colors['bg'], tight_layout=True)
        self.feat_canvas = FigureCanvas(self.feat_fig)
        feat_tab = QWidget(); QVBoxLayout(feat_tab).addWidget(self.feat_canvas)
        self.tabs.addTab(feat_tab, "Features")
        layout.addWidget(self.tabs)

        # Connections
        self.fetch_button.clicked.connect(self.fetch_data)
        self.train_button.clicked.connect(self.train_model)
        self.test_button.clicked.connect(self.test_accuracy)
        self.reset_button.clicked.connect(self.reset)
        self.run_strat_button.clicked.connect(self.run_strategy)

    def fetch_data(self):
        ticker = self.ticker_edit.text().strip()
        if not ticker:
            QMessageBox.warning(self, "Input Error", "Enter a ticker.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.fetch_button.setEnabled(False)
        self.status_text.appendPlainText(f"Fetching {ticker}...")
        self.progress_bar.setValue(0)
        self.fetch_worker = FetchWorker(ticker, self.period_combo.currentText(), self.market_checkbox.isChecked())
        self.fetch_worker.progress.connect(self.progress_bar.setValue)
        self.fetch_worker.finished.connect(self.on_fetch_finished)
        self.fetch_worker.error.connect(self.on_error)
        self.fetch_worker.start()

    def on_fetch_finished(self, data: pd.DataFrame):
        QApplication.restoreOverrideCursor()
        self.data = data
        self.status_text.appendPlainText(f"Fetched {len(data)} rows.")
        try:
            latest = data['Close'].iloc[-1]
            self.status_text.appendPlainText(f"Latest Close: ₹{latest:,.2f}")
        except Exception:
            pass
        self.fetch_button.setEnabled(True); self.train_button.setEnabled(True); self.test_button.setEnabled(True)
        self.plot_price_plotly()
        self.plot_indicators()

    def plot_indicators(self):
        if self.data is None:
            return
        df = self.data
        selected = [k for k, cb in self.indicator_checks.items() if cb.isChecked()]
        show_macd = all(c in df.columns for c in ["MACD", "MACD_Signal", "MACD_Hist"]) and "MACD" in selected
        rows = 3 if show_macd else 2
        row_heights = [0.6, 0.2, 0.2] if show_macd else [0.7, 0.3]
        fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                             vertical_spacing=0.03, row_heights=row_heights)
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                name="Close",
                line=dict(color=colors["historical_line"]),
            ),
            row=1,
            col=1,
        )
        if "SMA20" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["SMA20"], name="SMA20", line=dict(color="orange")),
                row=1,
                col=1,
            )
        if "EMA20" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA20"], name="EMA20", line=dict(color="cyan")),
                row=1,
                col=1,
            )
        if "Bollinger" in selected and {"BB_Upper", "BB_Lower"} <= set(df.columns):
            fig.add_trace(
                go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper", line=dict(color="lightgray")),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower", line=dict(color="lightgray"),
                           fill="tonexty", fillcolor="rgba(180,180,180,0.2)"),
                row=1,
                col=1,
            )
        if "RSI14" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["RSI14"], name="RSI14", line=dict(color="magenta")),
                row=2,
                col=1,
            )
        if "ADX" in selected and "ADX" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["ADX"], name="ADX", line=dict(color="yellow")),
                row=2,
                col=1,
            )
        if "CCI" in selected and "CCI" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["CCI"], name="CCI", line=dict(color="white")),
                row=2,
                col=1,
            )
        if show_macd:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="cyan")),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["MACD_Signal"], name="MACD_Signal", line=dict(color="orange")),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD_Hist", marker_color="gray"),
                row=3,
                col=1,
            )
        fig.update_yaxes(title_text="Price", row=1, col=1)
        r2_range = [0, 100]
        if "CCI" in selected:
            r2_range = None
        fig.update_yaxes(title_text="RSI/ADX/CCI", range=r2_range, row=2, col=1)
        if show_macd:
            fig.update_yaxes(title_text="MACD", row=3, col=1)
        fig.update_layout(
            plot_bgcolor=colors["bg"],
            paper_bgcolor=colors["bg"],
            font=dict(color=colors["fg"]),
            hovermode="x unified",
            height=600,
            showlegend=True,
        )
        self.ind_plot = fig
        html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False)
        self.ind_view.setHtml(html)

    def train_model(self):
        if self.data is None:
            QMessageBox.warning(self, "No Data", "Fetch first.")
            return
        days = int(self.forecast_edit.text())
        mtype = self.model_combo.currentText().lower()
        epochs = self.epochs_slider.value()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.train_button.setEnabled(False); self.fetch_button.setEnabled(False)
        self.status_text.appendPlainText("Training...")
        self.progress_bar.setValue(0)
        self.train_worker = TrainWorker(
            self.data,
            days,
            model_type=mtype,
            time_steps=config["training"]["time_steps"],
            epochs=epochs,
            cross_validate=self.cv_checkbox.isChecked(),
            tune_trials=self.tune_spin.value(),
        )
        self.train_worker.progress.connect(self.progress_bar.setValue)
        self.train_worker.finished.connect(self.on_train_finished)
        self.train_worker.error.connect(self.on_error)
        self.train_worker.start()

    def on_train_finished(self, o, c, rmse_o, mae_o, mape_o, rmse_c, mae_c, mape_c, uncert, feat_imp):
        QApplication.restoreOverrideCursor()
        self.preds_open = o; self.preds_close = c; self.feature_importance = feat_imp
        fmt = lambda x: f"{x:,.2f}"
        self.status_text.appendPlainText(f"Next-day Open: ₹{fmt(o[0])}   Close: ₹{fmt(c[0])}")
        self.status_text.appendPlainText(f"Open Err(MAPE): {mape_o:.2f}%   Close Err(MAPE): {mape_c:.2f}%")
        self.train_button.setEnabled(True); self.fetch_button.setEnabled(True); self.test_button.setEnabled(True); self.run_strat_button.setEnabled(True)
        if not self.feature_importance or not any(v > 0 for v in self.feature_importance.values()):
            self.status_text.appendPlainText("Warning: Feature importance unavailable.")
        else:
            self.plot_feature_importance()
        self.plot_price_plotly()
        self.plot_indicators()

    def plot_price_plotly(self):
        if self.data is None:
            return
        df = self.data
        fig = go.Figure()
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
                increasing_line_color=colors["profit_positive"],
                decreasing_line_color=colors["profit_negative"],
            )
        )
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                marker_color=colors["profit_positive"],
                opacity=0.3,
                name="Volume",
                yaxis="y2",
            )
        )
        if self.preds_open is not None and len(self.preds_open) > 0:
            last = df.index[-1]
            fdates = [last + dt.timedelta(days=i + 1) for i in range(len(self.preds_open))]
            fig.add_trace(
                go.Scatter(
                    x=fdates,
                    y=self.preds_open,
                    mode="lines",
                    name="Pred Open",
                    line=dict(color=colors["prediction_line"], dash="dot"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fdates,
                    y=self.preds_close,
                    mode="lines",
                    name="Pred Close",
                    line=dict(color=colors["prediction_line"]),
                )
            )
        elif self.preds_open is not None:
            self.status_text.appendPlainText("Prediction arrays are empty; nothing to plot.")
        fig.update_layout(
            xaxis=dict(title="Date", showgrid=False),
            yaxis=dict(title="Price", side="left", showgrid=False),
            yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False),
            plot_bgcolor=colors["bg"],
            paper_bgcolor=colors["bg"],
            font=dict(color=colors["fg"]),
            legend=dict(orientation="h"),
            hovermode="x unified",
            height=600,
        )
        self.price_plot = fig
        html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False)
        self.price_view.setHtml(html)

    def plot_feature_importance(self):
        if not self.feature_importance: return
        self.feat_fig.clear(); ax = self.feat_fig.add_subplot(111); stylize(ax)
        items = sorted(self.feature_importance.items(), key=lambda x:-x[1])[:10]
        lbls, val = zip(*items); y = np.arange(len(lbls))
        ax.barh(y, val); ax.set_yticks(y); ax.set_yticklabels(lbls); ax.invert_yaxis()
        self.feat_fig.tight_layout(); self.feat_canvas.draw()

    def test_accuracy(self):
        if self.data is None:
            QMessageBox.warning(self, "No Data", "Fetch first.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.test_button.setEnabled(False)
        self.status_text.appendPlainText("Testing accuracy...")
        mtype = self.model_combo.currentText().lower()
        self.test_worker = TestWorker(self.data, model_type=mtype,
                                      time_steps=config["training"]["time_steps"],
                                      epochs=config["training"]["default_epochs"])
        self.test_worker.progress.connect(self.progress_bar.setValue)
        self.test_worker.finished.connect(self.on_test_finished)
        self.test_worker.error.connect(self.on_error)
        self.test_worker.start()

    def on_test_finished(self, pred_o, act_o, ae_o, re_o, pred_c, act_c, ae_c, re_c):
        QApplication.restoreOverrideCursor()
        fmt = lambda x: f"{x:,.2f}"
        self.status_text.appendPlainText(
            f"Test → Pred Open: ₹{fmt(pred_o)}  Act: ₹{fmt(act_o)}  "
            f"Pred Close: ₹{fmt(pred_c)}  Act: ₹{fmt(act_c)}"
        )
        self.status_text.appendPlainText(
            f"Open Err(MAPE): {re_o:.2f}%   Close Err(MAPE): {re_c:.2f}%"
        )
        QMessageBox.information(
            self,
            "Test Results",
            f"Open Pred: ₹{fmt(pred_o)}\nOpen Act: ₹{fmt(act_o)}\n" \
            f"Close Pred: ₹{fmt(pred_c)}\nClose Act: ₹{fmt(act_c)}"
        )
        self.test_button.setEnabled(True)
        self.progress_bar.setValue(0)

    def run_strategy(self):
        if self.data is None:
            QMessageBox.warning(self, "No Data", "Fetch and train first.")
            return
        if self.preds_close is None:
            QMessageBox.warning(self, "No Predictions", "Train model first.")
            return
        strat = self.strategy_combo.currentText()
        import strategies
        if strat == "Trend Following":
            signal = strategies.trend_following(self.data, self.preds_close)
            entries = signal > 0
            exits = signal.shift(1, fill_value=0) > 0
        elif strat == "Mean Reversion":
            signal = strategies.mean_reversion(self.data, self.preds_close)
            entries = signal > 0
            exits = signal.shift(1, fill_value=0) > 0
        elif strat == "Momentum":
            signal = strategies.momentum(self.data, self.preds_close)
            entries = signal > 0
            exits = signal.shift(1, fill_value=0) > 0
        else:  # Volatility Breakout
            signal = strategies.volatility_breakout(self.data, self.preds_close)
            entries = signal > 0
            exits = signal.shift(1, fill_value=0) > 0
        try:
            from backtest import run_strategy_backtest
        except ModuleNotFoundError:
            QMessageBox.warning(self, "Missing Dependency", "The 'vectorbt' package is required for backtesting.")
            return
        metrics = run_strategy_backtest(self.data["Close"], entries, exits)
        from utils import explain_performance
        summary = explain_performance(metrics)
        self.status_text.appendPlainText(summary)

    def export_chart(self):
        idx = self.tabs.currentIndex()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Chart",
            "chart.png" if idx else "chart.html",
            "PNG Files (*.png);;HTML Files (*.html);;All Files (*)",
        )
        if not path:
            return
        try:
            if idx == 0:
                if path.lower().endswith(".html"):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(pio.to_html(self.price_plot, include_plotlyjs="cdn"))
                else:
                    try:
                        pio.write_image(self.price_plot, path)
                    except ValueError as ve:
                        raise RuntimeError(
                            "Image export requires the 'kaleido' package"
                        ) from ve
            elif idx == 1:
                if path.lower().endswith(".html"):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(pio.to_html(self.ind_plot, include_plotlyjs="cdn"))
                else:
                    try:
                        pio.write_image(self.ind_plot, path)
                    except ValueError as ve:
                        raise RuntimeError(
                            "Image export requires the 'kaleido' package"
                        ) from ve
            else:
                fig = self.feat_fig
                fig.savefig(path)
        except Exception as e:
            QMessageBox.warning(self, "Export Failed", str(e))

    def reset(self):
        if QMessageBox.question(self, "Confirm", "Clear all data?") != QMessageBox.Yes:
            return
        self.data = None; self.preds_open = None; self.preds_close = None; self.feature_importance = None
        self.price_plot = go.Figure()
        self.price_view.setHtml("")
        self.ind_plot = go.Figure()
        self.ind_view.setHtml("")
        self.feat_fig.clear(); self.feat_canvas.draw()
        self.fetch_button.setEnabled(True); self.train_button.setEnabled(False); self.test_button.setEnabled(False); self.run_strat_button.setEnabled(False)
        self.progress_bar.setValue(0); self.status_text.clear()

    def on_error(self, msg):
        QApplication.restoreOverrideCursor()
        self.status_text.appendPlainText(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)
        self.fetch_button.setEnabled(True)
        # Only enable train/test when data is loaded
        self.train_button.setEnabled(self.data is not None)
        self.test_button.setEnabled(self.data is not None)
        self.run_strat_button.setEnabled(False)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
