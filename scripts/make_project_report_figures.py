"""Draw the two extra figures of the final project report from main-track result records.

Usage:
    python scripts/make_project_report_figures.py --runs-dir results/runs \
        --output-dir docs/report/figures
    python scripts/make_project_report_figures.py ... --overwrite   # replace existing figures

Same rules and style as ``make_report_figures.py`` (T-09b figures 1-5): main-track records only,
English axis labels, and existing figures are never replaced without ``--overwrite``.

- fig6_ablation_weights.png: IMDB F2 layer weights with global layers only / local layers only.
- fig7_mnli_small_weights.png: MNLI F2 layer weights, full data vs small data (H2, qualitative).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402

from layer_fusion.contracts import (  # noqa: E402
    DataAmount,
    DatasetName,
    FusionMethod,
    InputSetting,
    LayerSubset,
    ResultRecord,
)
from layer_fusion.judgment import select_main_records  # noqa: E402
from layer_fusion.layers import slots_for_subset  # noqa: E402
from layer_fusion.records import load_result_records  # noqa: E402
from make_report_figures import (  # noqa: E402
    BLUE,
    GREEN,
    VERMILION,
    cell,
    mean_std,
    seed_label,
)


def slot_label(slot: int) -> str:
    return "emb" if slot == 0 else str(slot)


def weight_stats(c: dict[int, ResultRecord], n: int, title: str) -> tuple[list[float], list[float]]:
    weights = [r.layer_weights for r in c.values()]
    if any(w is None or len(w) != n for w in weights):
        raise SystemExit(f"{title}: expected {n} layer weights per record")
    means, stds = zip(*(mean_std([w[i] for w in weights]) for i in range(n)), strict=True)
    return list(means), list(stds)


def draw_bars(
    ax, slots: tuple[int, ...], c: dict[int, ResultRecord], color: str, title: str
) -> None:
    means, stds = weight_stats(c, len(slots), title)
    xs = range(len(slots))
    ax.bar(xs, means, 0.7, color=color, alpha=0.85, yerr=stds, capsize=1.5,
           error_kw={"lw": 0.7}, zorder=2)
    ax.set_xticks(xs, [slot_label(s) for s in slots], fontsize=6.5)
    ax.set_ylabel("weight")
    ax.set_title(title, loc="left", fontsize=8)


def fig_ablation_weights(records: list[ResultRecord], path: Path) -> None:
    """IMDB F2 weights when only global or only local layers are offered (L512, Lfull)."""
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 3.6), gridspec_kw={"width_ratios": [8, 14]})
    for row, setting in enumerate((InputSetting.L512, InputSetting.LFULL)):
        for col, (subset, name, color) in enumerate(
            ((LayerSubset.GLOBAL_ONLY, "global layers only", BLUE),
             (LayerSubset.LOCAL_ONLY, "local layers only", GREEN))
        ):
            c = cell(records, DatasetName.IMDB, FusionMethod.F2, setting=setting, subset=subset)
            title = f"{setting.value}, {name} ({seed_label(c)})"
            draw_bars(axes[row][col], slots_for_subset(subset), c, color, title)
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    fig.suptitle("IMDB, F2 trained on one layer type", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_mnli_small_weights(records: list[ResultRecord], path: Path) -> None:
    """MNLI F2 weights over all 23 vectors: full data vs small data (1,000 per class)."""
    slots = slots_for_subset(LayerSubset.ALL)
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 3.2), sharex=True)
    for ax, (amount, name, color) in zip(
        axes,
        ((DataAmount.FULL, "full data", BLUE), (DataAmount.SMALL, "small data", VERMILION)),
        strict=True,
    ):
        c = cell(records, DatasetName.MNLI, FusionMethod.F2, amount=amount)
        draw_bars(ax, slots, c, color, f"MNLI, {name} ({seed_label(c)})")
    axes[0].tick_params(labelbottom=False)
    axes[-1].set_xlabel("layer (emb = embedding vector)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/report/figures"))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace figures that already exist (default: refuse and write nothing)",
    )
    args = parser.parse_args(argv)

    jobs = {
        "fig6_ablation_weights.png": fig_ablation_weights,
        "fig7_mnli_small_weights.png": fig_mnli_small_weights,
    }
    existing = [name for name in jobs if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing figures in {args.output_dir}: {', '.join(existing)}; "
            "pass --overwrite to replace them"
        )

    records = select_main_records(load_result_records(args.runs_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in jobs.items():
        draw(records, args.output_dir / name)
        print(f"[figures] wrote {args.output_dir / name}")


if __name__ == "__main__":
    main(sys.argv[1:])
