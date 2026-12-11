"""Draw the pipeline / fusion-head diagram (figure 1) of the final project report.

Usage:
    python scripts/make_architecture_figure.py --output-dir docs/report/figures
    python scripts/make_architecture_figure.py ... --overwrite   # replace an existing figure

No result records are read: the diagram shows the fixed design (SPEC.md, ADR 0004-0006, 0008).
Same style rules as ``make_report_figures.py``: English labels (no Korean font needed),
Okabe-Ito colours, and an existing figure is never replaced without ``--overwrite``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from layer_fusion.layers import GLOBAL_LAYERS, NUM_LAYERS  # noqa: E402

BLUE, GREEN, VERMILION, GRAY = "#0072B2", "#009E73", "#D55E00", "#6B6B6B"
FROZEN_FILL, TRAINED_FILL, CARD_FILL = "#EEF3F8", "#FBEFE6", "#FFFFFF"
NAME = "fig0_architecture.png"


def box(ax, x: float, y: float, w: float, h: float, text: str, fill: str, *, size: float = 7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fill, ec=GRAY, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.35)


def arrow(ax, x0: float, x1: float, y: float) -> None:
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8,
                                 color=GRAY, lw=0.9))


def layer_strip(ax, x: float, y: float, w: float, h: float) -> None:
    """22 cells, global attention layers in blue and local (sliding-window) layers in green."""
    cw = w / NUM_LAYERS
    for i in range(1, NUM_LAYERS + 1):
        colour = BLUE if i in GLOBAL_LAYERS else GREEN
        ax.add_patch(Rectangle((x + (i - 1) * cw, y), cw * 0.86, h, fc=colour, ec="none"))
    ax.text(x, y - 0.025, "1", fontsize=5.5, ha="left", va="top", color=GRAY)
    ax.text(x + w, y - 0.025, "22", fontsize=5.5, ha="right", va="top", color=GRAY)


def draw(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.set_xlim(-0.01, 1.01)  # margin so the outer box edges are not clipped
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- top row: the pipeline ----
    y, h = 0.62, 0.25
    xs = [0.005, 0.165, 0.385, 0.565, 0.725, 0.865]
    ws = [0.135, 0.195, 0.155, 0.135, 0.115, 0.13]
    box(ax, xs[0], y, ws[0], h,
        "Input text\n\nMNLI: premise\n[SEP] hypothesis\n\nSST-2, IMDB:\none text",
        CARD_FILL, size=6.2)
    box(ax, xs[1], y, ws[1], h, "ModernBERT-base\n(frozen)\n\n\n", FROZEN_FILL)
    layer_strip(ax, xs[1] + 0.015, y + 0.055, ws[1] - 0.03, 0.035)
    box(ax, xs[2], y, ws[2], h,
        "23 layer vectors\nemb + layers 1-22\n\ntoken mean, no pad\n768-d each",
        FROZEN_FILL, size=6.8)
    box(ax, xs[3], y, ws[3], h, "Per-layer\nLayerNorm\n\n(no learnable\nparameters)",
        TRAINED_FILL, size=6.8)
    box(ax, xs[4], y, ws[4], h, "Fusion\n\nB0 / F1 / F2\nF3 / F4 / B0+", TRAINED_FILL, size=6.8)
    box(ax, xs[5], y, ws[5], h, "Linear\nclassifier\n\nlabel\n(3 or 2 classes)",
        TRAINED_FILL, size=6.8)
    for i in range(5):
        arrow(ax, xs[i] + ws[i] + 0.004, xs[i + 1] - 0.004, y + h / 2)

    # brackets: what is cached once vs trained per run
    def bracket(x0: float, x1: float, label: str, colour: str) -> None:
        yb = y + h + 0.035
        ax.plot([x0, x0, x1, x1], [yb - 0.015, yb, yb, yb - 0.015], color=colour, lw=0.9)
        ax.text((x0 + x1) / 2, yb + 0.012, label, ha="center", va="bottom", fontsize=7,
                color=colour)

    bracket(xs[1], xs[2] + ws[2], "extracted once and cached: [N, 23, 768]", BLUE)
    bracket(xs[3], xs[5] + ws[5], "trained in every run (head only)", VERMILION)

    # legend for the layer strip
    ax.add_patch(Rectangle((xs[1] + 0.005, y - 0.075), 0.012, 0.022, fc=BLUE, ec="none"))
    ax.text(xs[1] + 0.022, y - 0.064, "global attention (8 layers)", fontsize=6, va="center")
    ax.add_patch(Rectangle((xs[1] + 0.005, y - 0.110), 0.012, 0.022, fc=GREEN, ec="none"))
    ax.text(xs[1] + 0.022, y - 0.099, "local, +/-64 tokens = 129-token window (14)",
            fontsize=6, va="center")

    # ---- bottom row: the six heads ----
    cards = [
        ("B0", "baseline", "last layer only", "$z=\\hat h_{22}$"),
        ("F1", "uniform mean", "same weight 1/23", "$z=\\frac{1}{23}\\sum_l \\hat h_l$"),
        ("F2", "learned weights", "one weight per layer\n(same for every doc)",
         "$z=\\sum_l \\mathrm{softmax}(w)_l\\,\\hat h_l$"),
        ("F3", "concatenation", "last 4 layers (19-22)", "$z=[\\hat h_{19};\\ldots;\\hat h_{22}]$"),
        ("F4", "per-document", "$a=\\mathrm{softmax}(W\\bar h+b)$",
         "$z=\\sum_l a_l\\,\\hat h_l$"),
        ("B0+", "control, params = F4", "last layer + MLP\n(26 hidden, MNLI)",
         "$z=\\mathrm{ReLU}(W\\hat h_{22}+b)$"),
    ]
    cw, gap, cy, ch = 0.155, 0.011, 0.06, 0.30
    ax.text(0.005, cy + ch + 0.03, "Fusion heads  ($\\hat h_l$ = layer vector $l$ after per-layer "
            "LayerNorm, $\\bar h$ = mean of the 23,  $z$ goes to the linear classifier)",
            fontsize=7, va="bottom")
    for i, (name, kind, desc, formula) in enumerate(cards):
        x = 0.005 + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((x, cy), cw, ch, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    fc=CARD_FILL, ec=GRAY, lw=0.8))
        cx = x + cw / 2
        ax.text(cx, cy + ch - 0.025, name, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(cx, cy + ch - 0.075, kind, ha="center", va="top", fontsize=6.0, color=GRAY)
        ax.text(cx, cy + ch * 0.42, desc, ha="center", va="center", fontsize=6.2, linespacing=1.3)
        ax.text(cx, cy + ch * 0.15, formula, ha="center", va="center", fontsize=6.4)

    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("docs/report/figures"))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the figure if it already exists (default: refuse and write nothing)",
    )
    args = parser.parse_args(argv)
    path = args.output_dir / NAME
    if path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {path}; pass --overwrite to replace it")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw(path)
    print(f"[figures] wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
