"""scripts/judge_and_report.py (T-08a): result records -> judgment -> report artifacts."""

from __future__ import annotations

import csv
import importlib.util
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")

from layer_fusion.contracts import (  # noqa: E402
    BackboneCondition,
    CacheMetadata,
    DataAmount,
    DatasetName,
    FusionMethod,
    InputSetting,
    PredictionRecord,
    ResultRecord,
    RunConfig,
    RunKind,
    Verdict,
)
from layer_fusion.inputs import assign_length_bucket  # noqa: E402
from layer_fusion.judgment import judge_hypotheses, load_decision_rules  # noqa: E402
from layer_fusion.layers import NUM_LAYER_VECTORS  # noqa: E402
from layer_fusion.records import save_result_record  # noqa: E402
from layer_fusion.runner import run_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "configs" / "decision_rules.yaml"  # status: locked (T-07a); fixtures re-draft it
_spec = importlib.util.spec_from_file_location(
    "judge_and_report_cli", ROOT / "scripts" / "judge_and_report.py"
)
assert _spec is not None and _spec.loader is not None
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


@pytest.fixture
def runs_dir(noisy_provider, make_run_config, tmp_path: Path):  # type: ignore[no-untyped-def]
    """Write records to a runs directory: ``write(main=[methods], debug=[methods])``."""
    provider = noisy_provider(train_size=120, eval_size=40)
    out = tmp_path / "runs"

    def write(main=(), debug=()):  # type: ignore[no-untyped-def]
        for kind, methods in ((RunKind.MAIN, main), (RunKind.DEBUG, debug)):
            for method in methods:
                config = make_run_config(provider, fusion_method=method, epochs=2, run_kind=kind)
                save_result_record(run_experiment(config, provider, device="cpu"), out)
        return out

    return write


def _args(runs: Path, out: Path, *extra: str, rules: Path = RULES) -> list[str]:
    return ["--runs-dir", str(runs), "--rules", str(rules), "--output-dir", str(out), *extra]


@pytest.fixture
def exploratory_rules(tmp_path: Path) -> Path:
    """The real rules, re-drafted, with only the exploratory hypotheses kept.

    Dropping the confirmatory hypotheses lets main records of any fusion method reach the
    report without needing the full set of B0/F-method cells they judge. ``status`` is put
    back to ``draft`` so these tests keep exercising the ``--allow-draft-rules`` path.
    """
    import yaml

    doc = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    doc["status"] = "draft"
    doc["hypotheses"] = {
        hid: spec for hid, spec in doc["hypotheses"].items() if spec["type"] == "exploratory"
    }
    assert doc["hypotheses"], "expected exploratory hypotheses in the draft rules"
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def tbd_rules(tmp_path: Path) -> Path:
    """The rules re-drafted with the McNemar level put back to TBD (null), as before the lock."""
    import yaml

    doc = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    doc["status"] = "draft"
    doc["criteria"]["mcnemar_alpha"] = None
    path = tmp_path / "tbd_rules.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return path


def test_confirmatory_hypotheses_with_tbd_rules_are_refused_not_guessed(  # type: ignore[no-untyped-def]
    runs_dir, tbd_rules, tmp_path: Path
) -> None:
    out = tmp_path / "report"
    with pytest.raises(SystemExit, match="is TBD"):
        cli.main(_args(runs_dir(main=[FusionMethod.B0, FusionMethod.F2]), out,
                       "--allow-draft-rules", rules=tbd_rules))
    assert not out.exists()


def test_draft_rules_are_refused_without_the_flag(  # type: ignore[no-untyped-def]
    runs_dir, exploratory_rules, tmp_path: Path
) -> None:
    out = tmp_path / "report"
    with pytest.raises(SystemExit, match="needs 'locked'"):
        cli.main(_args(runs_dir(debug=[FusionMethod.B0]), out, rules=exploratory_rules))
    assert not out.exists()


def test_debug_records_never_reach_the_result_table(  # type: ignore[no-untyped-def]
    runs_dir, exploratory_rules, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "report"
    runs = runs_dir(debug=[FusionMethod.B0, FusionMethod.F4])
    paths = cli.main(_args(runs, out, "--allow-draft-rules", rules=exploratory_rules))

    printed = capsys.readouterr().out
    assert "draft rules (not for the report)" in printed
    assert "records: 2 loaded, 0 main, 2 excluded (debug/reproduction)" in printed
    assert not (out / "summary_table.csv").exists()
    assert all(p.name != "summary_table.csv" for p in paths)


def test_only_main_cells_appear_when_records_are_mixed(  # type: ignore[no-untyped-def]
    runs_dir, exploratory_rules, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "report"
    runs = runs_dir(main=[FusionMethod.B0], debug=[FusionMethod.F2, FusionMethod.F4])
    paths = cli.main(_args(runs, out, "--allow-draft-rules", rules=exploratory_rules))

    assert "records: 3 loaded, 1 main, 2 excluded (debug/reproduction)" in capsys.readouterr().out
    assert out / "summary_table.csv" in paths
    with open(out / "summary_table.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["fusion_method"] for row in rows] == ["B0"]
    for path in paths:
        if path.suffix == ".csv":
            assert "debug" not in path.read_text(encoding="utf-8")


def test_existing_report_is_never_overwritten(  # type: ignore[no-untyped-def]
    runs_dir, exploratory_rules, tmp_path: Path
) -> None:
    out = tmp_path / "report"
    runs = runs_dir(main=[FusionMethod.B0])
    cli.main(_args(runs, out, "--allow-draft-rules", rules=exploratory_rules))
    before = (out / "summary_table.csv").read_bytes()
    with pytest.raises(SystemExit, match="already contains report artifacts"):
        cli.main(_args(runs, out, "--allow-draft-rules", rules=exploratory_rules))
    assert (out / "summary_table.csv").read_bytes() == before


def test_missing_runs_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no runs directory"):
        cli.main(_args(tmp_path / "nope", tmp_path / "report", "--allow-draft-rules"))


# --- PR #41 review: one F1 Lfull document with a broken length (H5b auxiliary arm) ----------

# docs 0-99 fit in 512 tokens, 100-149 are 513-1024 long, 150-199 are over 1024.
_IMDB_LENGTHS = [300] * 100 + [700] * 50 + [1500] * 50
_LFULL_CAP = 4096


def _cache_meta(setting: InputSetting) -> CacheMetadata:
    """The cache metadata matrix.py gives each input setting (Lfull cap 4,096, ADR 0006)."""
    cap, rule = {
        InputSetting.L512: (512, "head_128_tail_382"),
        InputSetting.LFULL: (_LFULL_CAP, "none"),
    }[setting]
    return CacheMetadata(
        model_name="answerdotai/ModernBERT-base",
        transformers_version="5.23.0",
        attn_implementation="sdpa",
        torch_compile=False,
        input_setting=setting,
        max_length_cap=cap,
        truncation_rule=rule,
        include_special_tokens_in_pool=True,
        dtype="float16",
    )


def _imdb_record(
    method: FusionMethod, setting: InputSetting, seed: int, errors: set[int]
) -> ResultRecord:
    """One frozen IMDB run; seed 0 selects the learning rate and seeds 1, 2 reuse it."""
    predictions = []
    for i, length in enumerate(_IMDB_LENGTHS):
        label = i % 2
        predictions.append(
            PredictionRecord(
                doc_id=f"imdb-{i:05d}",
                label=label,
                prediction=1 - label if i in errors else label,
                token_length=length,
                length_bucket=assign_length_bucket(length),
            )
        )
    selection = seed == 0
    config = RunConfig(
        dataset=DatasetName.IMDB,
        data_amount=DataAmount.FULL,
        fusion_method=method,
        backbone_condition=BackboneCondition.FROZEN,
        seed=seed,
        input_setting=setting,
        expected_cache_meta=_cache_meta(setting),
        fixed_lr=None if selection else 1e-3,
        lr_selection_seed=None if selection else 0,
    )
    return ResultRecord(
        run_id=f"imdb-full-{method.value}-all-frozen-{setting.value}-s{seed}-main",
        config=config,
        selected_lr=1e-3,
        lr_tuning_scores={1e-3: 0.1},
        eval_error_rate=len(errors) / len(_IMDB_LENGTHS),
        predictions=predictions,
        trainable_params=1538 if method is FusionMethod.B0 else 1561,
        train_seconds=1.0,
        layer_weights=[1 / NUM_LAYER_VECTORS] * NUM_LAYER_VECTORS
        if method is FusionMethod.F2
        else None,
        lr_selection_seed=0,
    )


# (L512 errors, Lfull errors) per method as functions of the seed: the longer input helps F2
# more than B0, so the locked rules judge H5b supported.
_H5B_ERRORS = {
    FusionMethod.B0: (lambda s: set(range(100, 180 + s)), lambda s: set(range(100, 170))),
    FusionMethod.F1: (lambda s: set(range(100, 170 + s)), lambda s: set(range(100, 150))),
    FusionMethod.F2: (lambda s: set(range(100, 160 + s)), lambda s: set(range(100, 130))),
}


def _h5b_records() -> list[ResultRecord]:
    """B0/F1/F2 x L512/Lfull x 3 seeds of the IMDB length experiment, every length intact."""
    return [
        _imdb_record(method, setting, seed, fn(seed))
        for method, (l512, lfull) in _H5B_ERRORS.items()
        for seed in range(3)
        for setting, fn in ((InputSetting.L512, l512), (InputSetting.LFULL, lfull))
    ]


def _break_one_long_lfull_length(
    records: list[ResultRecord], method: FusionMethod, token_length: int | None
) -> tuple[list[ResultRecord], str, str]:
    """Set ``token_length`` of one long document in one Lfull run of ``method``; bucket kept.

    Returns the records, the changed run id and the changed document id.
    """
    target = next(
        r
        for r in records
        if r.config.fusion_method is method and r.config.input_setting is InputSetting.LFULL
    )
    doc = next(p for p in target.predictions if (p.token_length or 0) > 512)
    changed = replace(
        target,
        predictions=[
            replace(p, token_length=token_length) if p is doc else p for p in target.predictions
        ],
    )
    return [changed if r is target else r for r in records], target.run_id, doc.doc_id


def _save_all(records: list[ResultRecord], runs: Path) -> Path:
    for record in records:
        save_result_record(record, runs)
    return runs


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("token_length", "reason"),
    [
        (None, "has no token_length"),
        (5000, f"has 5000 tokens > Lfull max_length_cap {_LFULL_CAP}"),
    ],
    ids=["length-missing", "length-over-cap"],
)
def test_one_broken_f1_lfull_length_skips_only_the_split_and_the_report_is_written(  # type: ignore[no-untyped-def]
    token_length: int | None, reason: str, tmp_path: Path, capsys
) -> None:
    """F1 only feeds the H5b split: the CLI must still judge H5b and write every report file.

    The broken run is kept out of the document-level tables only, so neither the missing nor
    the 5,000-token length reaches the view-ratio or length-bucket numbers.
    """
    intact = _h5b_records()
    broken, run_id, doc_id = _break_one_long_lfull_length(intact, FusionMethod.F1, token_length)
    baseline_out, out = tmp_path / "baseline_report", tmp_path / "report"
    baseline = cli.main(_args(_save_all(intact, tmp_path / "intact_runs"), baseline_out))
    capsys.readouterr()

    paths = cli.main(_args(_save_all(broken, tmp_path / "runs"), out))

    printed = capsys.readouterr().out
    assert f"H5b decomposition skipped: F1 Lfull run {run_id!r}" in printed
    assert doc_id in printed and reason in printed
    assert sorted(p.name for p in paths) == sorted(p.name for p in baseline)
    h5b = [row for row in _rows(out / "hypothesis_table.csv") if row["hypothesis_id"] == "H5b"]
    assert [row["verdict"] for row in h5b] == [Verdict.SUPPORTED.value]
    for name in ("hypothesis_table.csv", "summary_table.csv", "view_ratio_table.csv"):
        assert (out / name).read_bytes() == (baseline_out / name).read_bytes(), name

    def is_f1_lfull(row: dict[str, str]) -> bool:
        return row["fusion_method"] == "F1" and row["input_setting"] == "Lfull"

    buckets, baseline_buckets = (
        _rows(out / "length_bucket_table.csv"),
        _rows(baseline_out / "length_bucket_table.csv"),
    )
    assert [r for r in buckets if not is_f1_lfull(r)] == [
        r for r in baseline_buckets if not is_f1_lfull(r)
    ]
    f1_lfull = [r for r in buckets if is_f1_lfull(r)]
    assert f1_lfull and {r["n_seeds"] for r in f1_lfull} == {"2"}
    assert [(r["length_bucket"], r["n_docs"]) for r in f1_lfull] == [
        (r["length_bucket"], r["n_docs"]) for r in baseline_buckets if is_f1_lfull(r)
    ]


@pytest.mark.parametrize("method", [FusionMethod.B0, FusionMethod.F2])
@pytest.mark.parametrize(
    ("token_length", "reason"),
    [
        (None, "has no token_length"),
        (5000, f"has 5000 tokens > Lfull max_length_cap {_LFULL_CAP}"),
    ],
    ids=["length-missing", "length-over-cap"],
)
def test_a_broken_b0_or_f2_lfull_length_is_still_refused(
    method: FusionMethod, token_length: int | None, reason: str, tmp_path: Path
) -> None:
    """B0 and F2 decide H5b, so their Lfull length check stays strict: no report at all."""
    broken, _, _ = _break_one_long_lfull_length(_h5b_records(), method, token_length)
    out = tmp_path / "report"

    with pytest.raises(SystemExit, match=reason):
        cli.main(_args(_save_all(broken, tmp_path / "runs"), out))
    assert not out.exists()


def _change_f1_lfull_run(
    records: list[ResultRecord],
    seed: int,
    change: Callable[[list[PredictionRecord]], list[PredictionRecord]],
) -> tuple[list[ResultRecord], str]:
    """Apply ``change`` to the predictions of the F1 Lfull run of ``seed``; every other run is
    intact. Returns the records and the changed run id."""
    target = next(
        r
        for r in records
        if r.config.fusion_method is FusionMethod.F1
        and r.config.input_setting is InputSetting.LFULL
        and r.config.seed == seed
    )
    changed = replace(target, predictions=change(list(target.predictions)))
    return [changed if r is target else r for r in records], target.run_id


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    ("new_id", "reason"),
    [(None, r"evaluates doc 'imdb-\d+' twice"), ("imdb-renamed", "same documents")],
    ids=["duplicate-id", "renamed-id"],
)
def test_an_f1_lfull_run_left_unchecked_must_still_evaluate_the_same_documents(
    seed: int, new_id: str | None, reason: str, tmp_path: Path
) -> None:
    """PR #41 review: a run whose lengths are skipped still has its doc ids checked.

    One long document loses its length (so H5b leaves the run unchecked) and another long
    document takes a repeated or a new id. Seed 0 is the first run of its cell, so its ids must
    not become the reference that only they are compared with: both seeds are refused.
    """

    def change(preds: list[PredictionRecord]) -> list[PredictionRecord]:
        first, second = [p for p in preds if (p.token_length or 0) > 512][:2]
        doc_id = first.doc_id if new_id is None else new_id
        return [
            replace(p, token_length=None)
            if p is first
            else replace(p, doc_id=doc_id)
            if p is second
            else p
            for p in preds
        ]

    broken, _ = _change_f1_lfull_run(_h5b_records(), seed, change)
    out = tmp_path / "report"

    with pytest.raises(SystemExit, match=reason):
        cli.main(_args(_save_all(broken, tmp_path / "runs"), out))
    assert not out.exists()


_ONE_BROKEN_F1_LFULL_DOCUMENT = {
    "long-length-missing": (lambda p: p.token_length > 512, {"token_length": None}),
    "long-length-and-bucket-missing": (
        lambda p: p.token_length > 512,
        {"token_length": None, "length_bucket": None},
    ),
    "short-length-missing": (lambda p: p.token_length <= 512, {"token_length": None}),
}


@pytest.mark.parametrize(
    ("is_target", "fields"),
    list(_ONE_BROKEN_F1_LFULL_DOCUMENT.values()),
    ids=list(_ONE_BROKEN_F1_LFULL_DOCUMENT),
)
def test_the_judgment_and_the_report_leave_out_the_same_unchecked_seed_per_length_bucket(
    is_target: Callable[[PredictionRecord], bool], fields: dict[str, object], tmp_path: Path
) -> None:
    """PR #41 review: ``length_bucket_analysis`` and length_bucket_table.csv count the same seeds.

    A long document without a length kept 3 seeds in the judgment but 2 in the CSV; with its
    bucket gone too, or a short document without a length (the <=512 check), the judgment
    stopped. The run H5b leaves unchecked is now out of both, so both say ``n_seeds=2``.
    """

    def change(preds: list[PredictionRecord]) -> list[PredictionRecord]:
        doc = next(p for p in preds if is_target(p))
        return [replace(p, **fields) if p is doc else p for p in preds]  # type: ignore[arg-type]

    broken, run_id = _change_f1_lfull_run(_h5b_records(), 0, change)
    out = tmp_path / "report"

    report = judge_hypotheses(broken, load_decision_rules(str(RULES)))
    paths = cli.main(_args(_save_all(broken, tmp_path / "runs"), out))

    analysis = report.length_bucket_analysis
    assert analysis["length_unchecked_runs"] == [run_id]
    assert run_id in analysis["le512_check"]["F1"]["unavailable"]
    assert analysis["le512_check"]["F2"]["same_documents"] is True
    judged = {
        (label, bucket): (row["n_docs"], row["n_seeds"])
        for label, rows in analysis["buckets"].items()
        for bucket, row in rows.items()
    }
    assert out / "length_bucket_table.csv" in paths
    cell_fields = (
        "dataset",
        "data_amount",
        "backbone_condition",
        "input_setting",
        "fusion_method",
        "layer_subset",
    )
    exported = {
        ("/".join(row[f] for f in cell_fields), row["length_bucket"]): (
            int(row["n_docs"]),
            int(row["n_seeds"]),
        )
        for row in _rows(out / "length_bucket_table.csv")
    }
    assert judged == exported
    f1_lfull = {k: v for k, v in judged.items() if k[0] == "imdb/full/frozen/Lfull/F1/all"}
    assert f1_lfull and {n_seeds for _, n_seeds in f1_lfull.values()} == {2}


def _change_every_f1_lfull_run(
    records: list[ResultRecord], change: Callable[[list[PredictionRecord]], list[PredictionRecord]]
) -> tuple[list[ResultRecord], list[str]]:
    """Apply ``change`` to every F1 Lfull seed; returns the records and the changed run ids."""
    changed: list[ResultRecord] = []
    run_ids: list[str] = []
    for record in records:
        if (
            record.config.fusion_method is FusionMethod.F1
            and record.config.input_setting is InputSetting.LFULL
        ):
            record = replace(record, predictions=change(list(record.predictions)))
            run_ids.append(record.run_id)
        changed.append(record)
    return changed, run_ids


@pytest.mark.parametrize(
    ("new_id", "reason"),
    [(None, r"evaluates doc 'imdb-\d+' twice"), ("imdb-renamed", "same documents")],
    ids=["duplicate-id", "renamed-id"],
)
def test_f1_lfull_seeds_all_left_unchecked_must_evaluate_the_documents_of_b0_and_f2(
    new_id: str | None, reason: str, tmp_path: Path
) -> None:
    """PR #41 review: with every F1 Lfull seed unchecked, the seeds agree with each other.

    Each seed loses one long length and gives another long document the same new id, so only
    a checked run of the same evaluation set (B0/F2 Lfull) can show the documents are wrong.
    Before, the summary table counted the three seeds as they were.
    """

    def change(preds: list[PredictionRecord]) -> list[PredictionRecord]:
        first, second = [p for p in preds if (p.token_length or 0) > 512][:2]
        doc_id = first.doc_id if new_id is None else new_id
        return [
            replace(p, token_length=None)
            if p is first
            else replace(p, doc_id=doc_id)
            if p is second
            else p
            for p in preds
        ]

    broken, _ = _change_every_f1_lfull_run(_h5b_records(), change)
    out = tmp_path / "report"

    with pytest.raises(SystemExit, match=reason):
        cli.main(_args(_save_all(broken, tmp_path / "runs"), out))
    assert not out.exists()


def test_the_le512_check_names_why_f1_is_unavailable_when_every_f1_lfull_seed_is_left_out(
    tmp_path: Path,
) -> None:
    """PR #41 review: the F1 entry of the <=512 check said nothing, it was just gone.

    The doc ids are intact, so the report is written: F1 Lfull keeps its error rate in the
    summary (3 seeds), has no length-bucket rows, and its <=512 check is ``unavailable`` with
    the runs and the reason. B0 and F2 are checked as before.
    """

    def change(preds: list[PredictionRecord]) -> list[PredictionRecord]:
        doc = next(p for p in preds if p.token_length > 512)
        return [replace(p, token_length=None) if p is doc else p for p in preds]

    broken, run_ids = _change_every_f1_lfull_run(_h5b_records(), change)
    out = tmp_path / "report"

    report = judge_hypotheses(broken, load_decision_rules(str(RULES)))
    cli.main(_args(_save_all(broken, tmp_path / "runs"), out))

    checks = report.length_bucket_analysis["le512_check"]
    assert sorted(checks) == ["B0", "F1", "F2"]
    reason = checks["F1"]["unavailable"]
    assert "unchecked" in reason and all(run_id in reason for run_id in run_ids)
    assert checks["B0"]["same_documents"] is True and checks["F2"]["same_documents"] is True
    assert report.length_bucket_analysis["length_unchecked_runs"] == sorted(run_ids)

    def is_f1_lfull(row: dict[str, str]) -> bool:
        return row["fusion_method"] == "F1" and row["input_setting"] == "Lfull"

    summary = [r for r in _rows(out / "summary_table.csv") if is_f1_lfull(r)]
    assert [r["n_seeds"] for r in summary] == ["3"]
    assert not [r for r in _rows(out / "length_bucket_table.csv") if is_f1_lfull(r)]
    assert "imdb/full/frozen/Lfull/F1/all" not in report.length_bucket_analysis["buckets"]


def _drop_one_long_length(preds: list[PredictionRecord]) -> list[PredictionRecord]:
    """One long document loses its token_length, so H5b leaves the run unchecked; ids intact."""
    doc = next(p for p in preds if (p.token_length or 0) > 512)
    return [replace(p, token_length=None) if p is doc else p for p in preds]


@pytest.mark.parametrize("f4_first", [True, False], ids=["f4-first", "f4-last"])
def test_f1_lfull_seeds_all_left_unchecked_are_compared_with_b0_or_f2_not_with_another_method(
    f4_first: bool, tmp_path: Path
) -> None:
    """PR #41 review: SPEC names B0/F2 Lfull as the reference doc ids, whatever the order.

    A checked F4 Lfull run with no saved predictions shares the evaluation set. When it came
    first it became the reference, the intact F1 seeds failed against its empty id list and
    no report was written; when it came last the report was written.
    """
    from layer_fusion.reporting import generate_report_artifacts

    broken, _ = _change_every_f1_lfull_run(_h5b_records(), _drop_one_long_length)
    f4 = replace(
        _imdb_record(FusionMethod.F4, InputSetting.LFULL, 0, set()), predictions=[]
    )
    records = [f4, *broken] if f4_first else [*broken, f4]
    out = tmp_path / "report"

    paths = generate_report_artifacts(
        records, judge_hypotheses(records, load_decision_rules(str(RULES))), out
    )

    assert out / "summary_table.csv" in paths
    summary = {
        (r["fusion_method"], r["input_setting"]): r["n_seeds"]
        for r in _rows(out / "summary_table.csv")
    }
    assert summary[("F1", "Lfull")] == "3"


@pytest.mark.parametrize("seeds", [(0,), (0, 1, 2)], ids=["one-seed", "every-seed"])
def test_the_le512_check_names_why_f1_is_unavailable_when_f1_has_no_l512_runs(
    seeds: tuple[int, ...], tmp_path: Path
) -> None:
    """PR #41 review: without F1 L512 runs the F1 entry of the <=512 check was just gone.

    SPEC: a method with a run left out of the length analysis is ``unavailable`` with the run
    ids and the reason, whether or not the other input setting was run. The report is written.
    """
    records = [
        r
        for r in _h5b_records()
        if not (
            r.config.fusion_method is FusionMethod.F1
            and r.config.input_setting is InputSetting.L512
        )
    ]
    run_ids = []
    for seed in seeds:
        records, run_id = _change_f1_lfull_run(records, seed, _drop_one_long_length)
        run_ids.append(run_id)
    out = tmp_path / "report"

    report = judge_hypotheses(records, load_decision_rules(str(RULES)))
    paths = cli.main(_args(_save_all(records, tmp_path / "runs"), out))

    analysis = report.length_bucket_analysis
    assert analysis["length_unchecked_runs"] == sorted(run_ids)
    checks = analysis["le512_check"]
    assert sorted(checks) == ["B0", "F1", "F2"]
    reason = checks["F1"]["unavailable"]
    assert "unchecked" in reason and all(run_id in reason for run_id in run_ids)
    assert checks["B0"]["same_documents"] is True and checks["F2"]["same_documents"] is True
    assert out / "summary_table.csv" in paths
