"""Report scripts (T-09b): no silent overwrite of figures/PDF, no silent duplicate seeds.

CPU only. The figure drawers, the record loader and the browser are replaced with stubs, so these
tests check the guards in ``main()`` / ``cell()`` and not the drawing itself.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from layer_fusion.contracts import (
    BackboneCondition,
    DataAmount,
    DatasetName,
    FusionMethod,
    PredictionRecord,
    ResultRecord,
    RunConfig,
)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = (
    "fig1_mnli_methods.png",
    "fig2_effects.png",
    "fig3_imdb_length.png",
    "fig4_layer_weights.png",
    "fig5_learning_curves.png",
)
DRAWERS = (
    "fig_mnli_methods",
    "fig_effects",
    "fig_imdb_length",
    "fig_layer_weights",
    "fig_learning_curves",
)


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"report_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def figures() -> ModuleType:
    pytest.importorskip("matplotlib")
    return _load_script("make_report_figures")


@pytest.fixture(scope="module")
def pdf() -> ModuleType:
    return _load_script("build_report_pdf")


def _record(seed: int, run_id: str) -> ResultRecord:
    config = RunConfig(
        dataset=DatasetName.MNLI,
        data_amount=DataAmount.FULL,
        fusion_method=FusionMethod.B0,
        backbone_condition=BackboneCondition.FROZEN,
        seed=seed,
    )
    return ResultRecord(
        run_id=run_id,
        config=config,
        selected_lr=1e-3,
        lr_tuning_scores={1e-3: 0.0},
        eval_error_rate=0.0,
        predictions=[PredictionRecord(doc_id="mnli-0", label=0, prediction=0)],
        trainable_params=0,
        train_seconds=0.0,
    )


# --- make_report_figures.py ---------------------------------------------------------------


@pytest.fixture
def stub_drawing(figures: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Skip record loading; each drawer writes a marker file and logs its name."""
    drawn: list[str] = []
    monkeypatch.setattr(figures, "load_result_records", lambda _d: [])
    monkeypatch.setattr(figures, "select_main_records", lambda records: records)
    for drawer in DRAWERS:

        def draw(_records: object, path: Path, _name: str = drawer) -> None:
            drawn.append(_name)
            path.write_bytes(b"new")

        monkeypatch.setattr(figures, drawer, draw)
    return drawn


def test_figures_are_written_into_an_empty_directory(
    figures: ModuleType, stub_drawing: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "figures"

    figures.main(["--runs-dir", str(tmp_path / "runs"), "--output-dir", str(out)])

    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    assert stub_drawing == list(DRAWERS)


def test_figures_refuse_to_overwrite_and_write_nothing(
    figures: ModuleType, stub_drawing: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "figures"
    out.mkdir()
    (out / "fig3_imdb_length.png").write_bytes(b"old")  # only one of the five exists

    with pytest.raises(SystemExit, match="refusing to overwrite.*fig3_imdb_length.png"):
        figures.main(["--runs-dir", str(tmp_path / "runs"), "--output-dir", str(out)])

    assert stub_drawing == []
    assert [p.name for p in out.iterdir()] == ["fig3_imdb_length.png"]
    assert (out / "fig3_imdb_length.png").read_bytes() == b"old"


def test_figures_overwrite_only_with_the_flag(
    figures: ModuleType, stub_drawing: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "figures"
    out.mkdir()
    (out / "fig3_imdb_length.png").write_bytes(b"old")

    figures.main(
        ["--runs-dir", str(tmp_path / "runs"), "--output-dir", str(out), "--overwrite"]
    )

    assert (out / "fig3_imdb_length.png").read_bytes() == b"new"
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)


def test_cell_keys_records_by_seed(figures: ModuleType) -> None:
    records = [_record(0, "b0-s0"), _record(1, "b0-s1")]

    by_seed = figures.cell(records, DatasetName.MNLI, FusionMethod.B0)

    assert {s: r.run_id for s, r in by_seed.items()} == {0: "b0-s0", 1: "b0-s1"}


def test_cell_refuses_a_duplicate_seed_instead_of_keeping_the_last(figures: ModuleType) -> None:
    records = [_record(0, "b0-s0"), _record(1, "b0-s1"), _record(0, "b0-s0-again")]

    with pytest.raises(SystemExit, match="duplicate seed 0.*'b0-s0'.*'b0-s0-again'"):
        figures.cell(records, DatasetName.MNLI, FusionMethod.B0)


# --- build_report_pdf.py ------------------------------------------------------------------


@pytest.fixture
def fake_browser(pdf: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace Chrome/Edge: the 'browser' writes a one-page PDF to --print-to-pdf."""
    calls: list[list[str]] = []
    monkeypatch.setattr(pdf, "find_browser", lambda _explicit: "fake-browser")

    def run(cmd: list[str], **_kwargs: object) -> None:
        calls.append(cmd)
        target = next(a.split("=", 1)[1] for a in cmd if a.startswith("--print-to-pdf="))
        Path(target).write_bytes(b"%PDF-1.4 /Type /Pages /Count 1 >>")

    monkeypatch.setattr(pdf.subprocess, "run", run)
    return calls


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "report.md"
    source.write_text("# Report\n\nbody\n", encoding="utf-8")
    return source


def test_pdf_refuses_to_overwrite_an_existing_file(
    pdf: ModuleType, fake_browser: list[list[str]], tmp_path: Path
) -> None:
    output = tmp_path / "report.pdf"
    output.write_bytes(b"old")

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        pdf.main(["--source", str(_source(tmp_path)), "--output", str(output)])

    assert fake_browser == []
    assert output.read_bytes() == b"old"


def test_pdf_overwrites_only_with_the_flag(
    pdf: ModuleType, fake_browser: list[list[str]], tmp_path: Path
) -> None:
    pytest.importorskip("markdown_it")
    output = tmp_path / "report.pdf"
    output.write_bytes(b"old")

    pdf.main(["--source", str(_source(tmp_path)), "--output", str(output), "--overwrite"])

    assert len(fake_browser) == 1
    assert output.read_bytes().startswith(b"%PDF")


def test_pdf_is_written_when_no_file_exists(
    pdf: ModuleType, fake_browser: list[list[str]], tmp_path: Path
) -> None:
    pytest.importorskip("markdown_it")
    output = tmp_path / "report.pdf"

    pdf.main(["--source", str(_source(tmp_path)), "--output", str(output)])

    assert output.is_file() and pdf.count_pages(output) == 1
