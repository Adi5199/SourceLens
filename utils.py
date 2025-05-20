import yaml
from pathlib import Path
import matplotlib.pyplot as plt

def load_config():
    path = Path(__file__).parent / "config.yaml"
    return yaml.safe_load(path.read_text())

config = load_config()
colors = config["plotting"]["theme"]

def stylize(ax):
    ax.set_facecolor(colors["plot_bg"])
    ax.grid(color=colors["plot_grid"], linestyle="--", linewidth=0.5, alpha=0.7)
    ax.title.set_color(colors["fg"])
    ax.xaxis.label.set_color(colors["fg"])
    ax.yaxis.label.set_color(colors["fg"])
    ax.tick_params(colors=colors["fg"])
    for spine in ax.spines.values():
        spine.set_color(colors["fg"])

# Apply global figure background
plt.rcParams["figure.facecolor"] = colors["plot_bg"]
