"""그림 공통 스타일"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import koreanize_matplotlib  # noqa: F401  (한글 폰트)
except ImportError:
    pass

C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "violet": "#6a4ce2", "gray": "#9a9a9a", "text": "#191919", "text2": "#666666", "grid": "#e6e6e6"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": C["text2"],
    "xtick.color": C["text2"], "ytick.color": C["text2"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": C["text"],
    "font.size": 10, "lines.linewidth": 2, "legend.frameon": False,
    "axes.unicode_minus": False,
})
