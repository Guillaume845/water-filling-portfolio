"""Shared style and paths for all figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# one color per algorithm, used everywhere (README, GIFs, notebook)
COLORS = {
    "secant": "#d62728", "bisection": "#7f7f7f", "illinois": "#ff7f0e",
    "newton": "#1f77b4", "sort": "#2ca02c", "pivot": "#9467bd",
    "projected gradient": "#1f77b4", "FISTA": "#17becf", "FISTA (strongly convex)": "#2ca02c",
    "Frank-Wolfe": "#ff7f0e", "away-step Frank-Wolfe": "#d62728", "mirror descent": "#9467bd",
}
LABELS = {
    "secant": "secant (original)", "bisection": "bisection", "illinois": "Illinois",
    "newton": "Newton, one-sided slope (Michelot)", "sort": "sorting", "pivot": "random pivot",
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT).as_posix())
