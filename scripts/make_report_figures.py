"""Draw the five compact figures of the final report (T-09b) from main-track result records.

Usage:
    python scripts/make_report_figures.py --runs-dir results/runs --output-dir docs/report/figures

Only main-track records are used (debug and reproduction records are excluded, ADR 0004/0009).
Axis labels are English on purpose: the figures must render without a Korean font installed.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from layer_fusion.contracts import (  # noqa: E402
    BackboneCondition,
    DataAmount,
    DatasetName,
    FusionMethod,
    InputSetting,
    LayerSubset,
    ResultRecord,
)
from layer_fusion.judgment import select_main_records  # noqa: E402
from layer_fusion.records import load_result_records  # noqa: E402

# Okabe-Ito (colour-blind safe); every series also differs in marker / line style.
BLUE, ORANGE, GREEN, VERMILION, SKY, GRAY = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#6B6B6B",
)
METHOD_COLOR = {
    FusionMethod.B0: GRAY,
    FusionMethod.F1: SKY,
    FusionMethod.F2: BLUE,
    FusionMethod.F3: GREEN,
    FusionMethod.F4: VERMILION,
    FusionMethod.B0_PLUS: ORANGE,
}
PCT = 100.0

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": 200,
    }
)


def cell(
    records: list[ResultRecord],
    dataset: DatasetName,
    method: FusionMethod,
    *,
    amount: DataAmount = DataAmount.FULL,
    backbone: BackboneCondition = BackboneCondition.FROZEN,
    setting: InputSetting | None = None,
    subset: LayerSubset = LayerSubset.ALL,
) -> dict[int, ResultRecord]:
    """Records of one experiment cell keyed by seed."""
    out = {
        r.config.seed: r
        for r in records
        if r.config.dataset is dataset
        and r.config.fusion_method is method
        and r.config.data_amount is amount
        and r.config.backbone_condition is backbone
        and r.config.input_setting is setting
        and r.config.layer_subset is subset
    }
    if not out:
        raise SystemExit(
            f"no records for {dataset.value}/{method.value}/{amount.value}/"
            f"{backbone.value}/{setting}"
        )
    return out


def errors(c: dict[int, ResultRecord]) -> dict[int, float]:
    return {s: r.eval_error_rate * PCT for s, r in c.items()}


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fig_mnli_methods(records: list[ResultRecord], path: Path) -> None:
    """MNLI frozen/full: error rate of every method with per-seed dots (H1)."""
    methods = [
        FusionMethod.B0,
        FusionMethod.F1,
        FusionMethod.F2,
        FusionMethod.F3,
        FusionMethod.F4,
        FusionMethod.B0_PLUS,
    ]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for x, m in enumerate(methods):
        per_seed = list(errors(cell(records, DatasetName.MNLI, m)).values())
        mean, std = mean_std(per_seed)
        ax.bar(x, mean, 0.62, color=METHOD_COLOR[m], alpha=0.85, zorder=2)
        ax.errorbar(x, mean, std, color="black", capsize=3, lw=1, zorder=3)
        ax.scatter([x] * len(per_seed), per_seed, s=6, color="black", zorder=4)
        ax.text(x, mean + std + 0.35, f"{mean:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(methods)), [m.value for m in methods])
    ax.set_ylim(36, 48)
    ax.set_ylabel("Evaluation error rate (%)")
    ax.set_title("MNLI, frozen backbone, full data (5 seeds; bar = mean, whisker = SD)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def effect_per_seed(
    base: dict[int, ResultRecord], cand: dict[int, ResultRecord], seeds: list[int]
) -> list[float]:
    """Error-rate improvement B0 - candidate in percentage points, per seed."""
    return [(base[s].eval_error_rate - cand[s].eval_error_rate) * PCT for s in seeds]


def fig_effects(records: list[ResultRecord], path: Path) -> None:
    """The fusion effect under different conditions: H3 (fine-tuning) and H2 (data amount)."""
    seeds = [0, 1, 2]
    mnli = DatasetName.MNLI
    f4_frozen = effect_per_seed(
        cell(records, mnli, FusionMethod.B0),
        cell(records, mnli, FusionMethod.F4),
        seeds,
    )
    ft = BackboneCondition.FINETUNE
    f4_tuned = effect_per_seed(
        cell(records, mnli, FusionMethod.B0, backbone=ft),
        cell(records, mnli, FusionMethod.F4, backbone=ft),
        seeds,
    )
    f2_full = effect_per_seed(
        cell(records, mnli, FusionMethod.B0), cell(records, mnli, FusionMethod.F2), seeds
    )
    small = DataAmount.SMALL
    f2_small = effect_per_seed(
        cell(records, mnli, FusionMethod.B0, amount=small),
        cell(records, mnli, FusionMethod.F2, amount=small),
        seeds,
    )
    groups = [
        ("H3: F4 effect", [("frozen", f4_frozen), ("fine-tuned", f4_tuned)]),
        ("H2: F2 effect", [("full data", f2_full), ("small data", f2_small)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.5), sharey=True)
    for ax, (title, conditions) in zip(axes, groups, strict=True):
        for x, (_name, values) in enumerate(conditions):
            mean, std = mean_std(values)
            ax.bar(x, mean, 0.55, color=BLUE if x == 0 else ORANGE, alpha=0.85, zorder=2)
            ax.errorbar(x, mean, std, color="black", capsize=3, lw=1, zorder=3)
            ax.scatter([x] * len(values), values, s=7, color="black", zorder=4)
            va, dy = ("bottom", 0.25) if mean >= 0 else ("top", -0.25)
            ax.text(x, mean + (std + 0.05) * (1 if mean >= 0 else -1) + dy, f"{mean:+.2f}",
                    ha="center", va=va, fontsize=7)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(conditions)), [c[0] for c in conditions])
        ax.set_title(title)
    axes[0].set_ylim(-2.4, 5.2)
    axes[0].set_ylabel("Error reduction vs B0 (pp)\n(> 0: fusion is better)")
    fig.suptitle("MNLI, common seeds 0-2 (bar = mean, whisker = SD, dots = seeds)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


BUCKETS = ("<=512", "512-1024", ">1024")


def bucket_errors(c: dict[int, ResultRecord]) -> dict[str, float]:
    """Mean over seeds of the per-bucket error rate (%)."""
    per_bucket: dict[str, list[float]] = defaultdict(list)
    for rec in c.values():
        wrong: dict[str, int] = defaultdict(int)
        total: dict[str, int] = defaultdict(int)
        for p in rec.predictions:
            b = p.length_bucket.value if p.length_bucket is not None else None
            if b is None:
                continue
            total[b] += 1
            wrong[b] += int(p.prediction != p.label)
        for b in total:
            per_bucket[b].append(wrong[b] / total[b] * PCT)
    return {b: statistics.fmean(v) for b, v in per_bucket.items()}


def fig_imdb_length(records: list[ResultRecord], path: Path) -> None:
    """IMDB: error by input setting (H5a/H5b) and the L512 -> Lfull gain per length bucket."""
    imdb = DatasetName.IMDB
    settings = [InputSetting.L128, InputSetting.L512, InputSetting.LFULL]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.4, 2.6), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    styles = {
        FusionMethod.B0: ("o", "--"),
        FusionMethod.F1: ("s", ":"),
        FusionMethod.F2: ("^", "-"),
    }
    for m, (marker, ls) in styles.items():
        stats = [
            mean_std(list(errors(cell(records, imdb, m, setting=s)).values())) for s in settings
        ]
        xs = range(len(settings))
        ax1.errorbar(xs, [s[0] for s in stats], [s[1] for s in stats], color=METHOD_COLOR[m],
                     marker=marker, ls=ls, lw=1.3, ms=4, capsize=2.5, label=m.value)
    ax1.set_xticks(range(len(settings)), [s.value for s in settings])
    ax1.set_ylabel("Evaluation error rate (%)")
    ax1.set_title("(a) By input setting (5 seeds)")
    ax1.legend(frameon=False, fontsize=7)

    width = 0.36
    for k, m in enumerate((FusionMethod.B0, FusionMethod.F2)):
        l512 = bucket_errors(cell(records, imdb, m, setting=InputSetting.L512))
        lfull = bucket_errors(cell(records, imdb, m, setting=InputSetting.LFULL))
        gains = [l512[b] - lfull[b] for b in BUCKETS]
        xs = [i + (k - 0.5) * width for i in range(len(BUCKETS))]
        ax2.bar(xs, gains, width, color=METHOD_COLOR[m], alpha=0.85, label=m.value, zorder=2)
        for x, g in zip(xs, gains, strict=True):
            ax2.text(x, g + (0.06 if g >= 0 else -0.06), f"{g:+.1f}", ha="center",
                     va="bottom" if g >= 0 else "top", fontsize=6.5)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylim(-0.55, 2.5)
    ax2.set_xticks(
        range(len(BUCKETS)), ["<=512\n(n=21,722)", "512-1024\n(n=2,811)", ">1024\n(n=467)"]
    )
    ax2.set_ylabel("Error reduction, L512 -> Lfull (pp)")
    ax2.set_title("(b) Gain by document length")
    ax2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_layer_weights(records: list[ResultRecord], path: Path) -> None:
    """F2 layer weights (mean over seeds, whisker = SD): MNLI vs SST-2 vs IMDB Lfull (H4, H5c)."""
    panels = [
        ("MNLI (5 seeds)", cell(records, DatasetName.MNLI, FusionMethod.F2), BLUE),
        ("SST-2 (3 seeds)", cell(records, DatasetName.SST2, FusionMethod.F2), GREEN),
        (
            "IMDB Lfull (5 seeds)",
            cell(records, DatasetName.IMDB, FusionMethod.F2, setting=InputSetting.LFULL),
            VERMILION,
        ),
    ]
    labels = ["emb"] + [str(i) for i in range(1, 23)]
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 4.6), sharex=True)
    for ax, (title, c, color) in zip(axes, panels, strict=True):
        weights = [r.layer_weights for r in c.values()]
        if any(w is None or len(w) != 23 for w in weights):
            raise SystemExit(f"{title}: expected 23 layer weights per record")
        means = [statistics.fmean(w[i] for w in weights) for i in range(23)]
        stds = [statistics.stdev([w[i] for w in weights]) for i in range(23)]
        ax.bar(range(23), means, 0.7, color=color, alpha=0.85, yerr=stds, capsize=1.5,
               error_kw={"lw": 0.7}, zorder=2)
        ax.set_ylabel("weight")
        ax.set_title(title, loc="left", fontsize=8)
    axes[-1].set_xticks(range(23), labels, fontsize=6.5)
    axes[-1].set_xlabel("layer (emb = embedding vector)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curves(records: list[ResultRecord], path: Path) -> None:
    """Tuning-split error per epoch of every seed: MNLI frozen (all methods) and fine-tuned."""
    mnli = DatasetName.MNLI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})
    frozen_methods = [
        FusionMethod.B0,
        FusionMethod.F1,
        FusionMethod.F2,
        FusionMethod.F3,
        FusionMethod.F4,
        FusionMethod.B0_PLUS,
    ]
    panels = [
        (ax1, [(m, cell(records, mnli, m)) for m in frozen_methods], "(a) Frozen backbone"),
        (
            ax2,
            [
                (m, cell(records, mnli, m, backbone=BackboneCondition.FINETUNE))
                for m in (FusionMethod.B0, FusionMethod.F4)
            ],
            "(b) Fine-tuned backbone",
        ),
    ]
    for ax, series, title in panels:
        for m, c in series:
            for k, rec in enumerate(c.values()):
                xs = [pt["epoch"] for pt in rec.learning_curve]
                ys = [pt["tuning_error"] * PCT for pt in rec.learning_curve]
                ax.plot(xs, ys, color=METHOD_COLOR[m], lw=0.9, alpha=0.8,
                        label=m.value if k == 0 else None)
        ax.set_xlabel("epoch")
        ax.set_title(title)
    ax1.set_ylabel("Tuning-split error rate (%)")
    ax1.legend(frameon=False, fontsize=6.5, ncol=3)
    ax2.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/report/figures"))
    args = parser.parse_args(argv)

    records = select_main_records(load_result_records(args.runs_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "fig1_mnli_methods.png": fig_mnli_methods,
        "fig2_effects.png": fig_effects,
        "fig3_imdb_length.png": fig_imdb_length,
        "fig4_layer_weights.png": fig_layer_weights,
        "fig5_learning_curves.png": fig_learning_curves,
    }
    for name, draw in jobs.items():
        draw(records, args.output_dir / name)
        print(f"[figures] wrote {args.output_dir / name}")


if __name__ == "__main__":
    main(sys.argv[1:])
