"""The accuracy figure at the top of the README (light and dark versions).

Reads paper/out/accuracy.json (written by paper/accuracy.py) and writes
assets/accuracy_light.svg and assets/accuracy_dark.svg.

Usage:  pip install matplotlib && python paper/readme_figure.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ACC = json.loads((ROOT / "paper" / "out" / "accuracy.json").read_text())
OUT = ROOT / "assets"

CONDITIONS = [("full", "FULL"), ("relative", "RELATIVE"), ("no_ts", "NO-TS"), ("shuffled", "SHUFFLED")]
# Fixed colour per model, the same in both panels.
MODELS = [("sonnet-5", "Sonnet-5"), ("glm-5.3-flash", "GLM-5.3-Flash"),
          ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B"), ("qwen3.5-9b", "Qwen3.5-9B")]
GAP = 5.5
TASKS = [("nba", "NBA  (150 questions)"), ("gdelt", "GDELT  (160 questions)")]

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  series=["#257de0", "#f47230", "#00b894", "#6a4ce2"]),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#2a2f36",
                 series=["#338ced", "#e76624", "#00a888", "#9887ef"]),
}


def draw(theme_name):
    t = THEMES[theme_name]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), facecolor=t["surface"])
    xs = range(len(CONDITIONS))
    for ax, (task, title) in zip(axes, TASKS):
        ax.set_facecolor(t["surface"])
        labels = []
        for i, (key, name) in enumerate(MODELS):
            if f"{key}/full" not in ACC[task]:
                continue
            color = t["series"][i]
            cells = [ACC[task][f"{key}/{c}"] for c, _ in CONDITIONS]
            ys = [c["accuracy"] * 100 for c in cells]
            ax.plot(xs, ys, color=color, lw=2, zorder=2)
            for x, y, c in zip(xs, ys, cells):
                significant = c.get("drop_from_full", {}).get("excludes_zero", False) and \
                    c["drop_from_full"]["delta"] > 0
                ax.scatter([x], [y], s=46, zorder=3, linewidths=2,
                           facecolor=color if significant else t["surface"], edgecolor=color)
            labels.append([ys[-1], name])
        # Space the end labels at least GAP points of accuracy apart, keeping their order.
        labels.sort(reverse=True)
        for k in range(1, len(labels)):
            labels[k][0] = min(labels[k][0], labels[k - 1][0] - GAP)
        for y, name in labels:
            ax.annotate(name, (xs[-1] + 0.12, y), va="center", fontsize=9, color=t["text"])
        ax.set_title(title, loc="left", color=t["text"], fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(list(xs), [lab for _, lab in CONDITIONS], color=t["text"])
        ax.set_xlim(-0.25, len(CONDITIONS) - 1 + 1.25)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", colors=t["muted"], length=0)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(t["grid"])
    axes[0].set_ylabel("Accuracy (%)", color=t["muted"])
    fig.text(0.01, 0.015, "Filled marker: accuracy drop from FULL whose paired 95% bootstrap "
             "interval excludes zero.  Hollow: not significant.", color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"accuracy_{theme_name}.svg"
    fig.savefig(path, facecolor=t["surface"], metadata={"Date": None})
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    for name in THEMES:
        draw(name)
