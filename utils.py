import logging
from pathlib import Path
import yaml

# Set up a module-level logger for the application
logger = logging.getLogger("stock_predictor")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

def load_config(config_path: Path = None) -> dict:
    """
    Load and return the application configuration from config.yaml.
    - Ensures 'training.min_lr' is a float.
    - Auto-injects 'training.val_split' = 1 - train_split if missing.
    """
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        # Convert min_lr to float if it's a string
        tr = cfg.get("training", {})
        min_lr = tr.get("min_lr")
        if isinstance(min_lr, str):
            try:
                tr["min_lr"] = float(min_lr)
                logger.info(f"Converted training.min_lr to float: {tr['min_lr']}")
            except ValueError:
                logger.warning(f"Could not convert training.min_lr '{min_lr}' to float")

        # Auto-inject val_split if missing
        train_split = tr.get("train_split")
        if train_split is not None and "val_split" not in tr:
            tr["val_split"] = 1.0 - train_split
            logger.info(f"Auto-injected training.val_split = {tr['val_split']:.2f}")

        logger.info(f"Loaded config from {config_path}")
        return cfg

    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise

config = load_config()

# Default color palette
_default_colors = {
    "bg": "#1F2937",              # dark gray background
    "fg": "#F9FAFB",              # light text
    "button_fetch_bg": "#3B82F6", # blue buttons
    "button_train_bg": "#10B981", # green train button
    "button_test_bg": "#F59E0B",  # amber test button
    "button_reset_bg": "#EF4444", # red reset button
    "header_fg": "#FFFFFF",       # white header text
    "historical_line": "#10B981", # green line for history
    "prediction_line": "#F59E0B", # amber for predictions
    "profit_positive": "#10B981", # green for up volume
    "profit_negative": "#EF4444"  # red for down volume
}

# Merge theme from config, fallback to defaults if keys missing
colors = {**_default_colors, **config.get("plotting", {}).get("theme", {})}

def stylize(ax):
    """
    Apply consistent dark-themed styling to a Matplotlib Axes.
    """
    ax.set_facecolor(colors["bg"])
    ax.title.set_color(colors["fg"])
    ax.tick_params(colors=colors["fg"], labelcolor=colors["fg"])
    for spine in ax.spines.values():
        spine.set_color(colors["fg"])


def explain_performance(metrics: dict) -> str:
    """Return a short plain-language summary of backtest metrics."""
    parts = []
    ret = metrics.get("Total Return")
    if ret is not None:
        parts.append(f"The strategy returned {ret*100:.1f}%.")
    dd = metrics.get("Max Drawdown")
    if dd is not None:
        parts.append(f"The maximum drawdown was {dd*100:.1f}%.")
    sharpe = metrics.get("Sharpe")
    if sharpe is not None:
        parts.append(f"Sharpe ratio: {sharpe:.2f}.")
    return " ".join(parts)
