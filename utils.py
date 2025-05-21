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

# Load configuration from YAML
def load_config(config_path: Path = None) -> dict:
    """
    Load and return the application configuration from config.yaml.
    Ensures numeric types for certain fields.
    """
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        # Convert min_lr to float if it's a string
        if isinstance(cfg.get("training", {}).get("min_lr"), str):
            try:
                cfg["training"]["min_lr"] = float(cfg["training"]["min_lr"])
            except ValueError:
                logger.warning(f"Could not convert training.min_lr '{cfg['training']['min_lr']}' to float")
        logger.info(f"Loaded config from {config_path}")
        return cfg
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise

# Define default color palette
colors = {
    "bg": "#1F2937",             # dark gray background
    "fg": "#F9FAFB",             # light text
    "button_fetch_bg": "#3B82F6",# blue buttons
    "header_fg": "#FFFFFF",      # white header text
    "historical_line": "#10B981",# green line for history
    "prediction_line": "#F59E0B",# amber for predictions
    "profit_positive": "#10B981",# green for up volume
    "profit_negative": "#EF4444" # red for down volume
}

# Apply styling to Matplotlib axes
def stylize(ax):
    """
    Apply consistent dark-themed styling to a Matplotlib Axes.
    """
    ax.set_facecolor(colors["bg"])
    ax.title.set_color(colors["fg"])
    ax.tick_params(colors=colors["fg"], labelcolor=colors["fg"])
    for spine in ax.spines.values():
        spine.set_color(colors["fg"])



