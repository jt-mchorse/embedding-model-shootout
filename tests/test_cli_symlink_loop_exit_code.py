"""A symlink loop as an output or a result file is exit 2, not a traceback (#285).

Measured on main (16806f5, macOS, Python 3.12.12): `corpus validate c.jsonl
--out m/loop`, where `m/loop` is a symlink to itself, ended in `RuntimeError:
Symlink loop from ...` at exit 1. So did `sweep run --out`, `sweep aggregate
--out`, `sweep plot --out-png`, and `sweep aggregate` / `sweep plot` over a
results directory holding a `*.json` link loop. The same-file comparisons that
run before each write called `Path.resolve()`, which raises `RuntimeError` on
a loop before Python 3.13.

These tests can only fail against the unfixed code on Python 3.11 or 3.12.
On 3.13+ `resolve()` returns the path and the unfixed code already exits 2,
so there every test here passes either way. CI runs 3.11 and 3.12.

The `test_control_*` tests pass against the unfixed code on every version.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from emb_shootout import cli, plot
from emb_shootout.cli import main
from emb_shootout.io_utils import resolve_or_absolute

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX symlinks")


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"chunk_id": f"c{i:03d}", "text": f"document number {i} discusses topic {i % 3}"}
        for i in range(20)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _loop(directory: Path, name: str = "loop") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / name
    link.symlink_to(name)
    return link


def _results_dir(tmp_path: Path) -> Path:
    """A results directory holding one real result from the hash provider."""
    results = tmp_path / "results"
    results.mkdir()
    out = results / "hash.json"
    args = ["sweep", "run", "--provider", "hash", "--queries", "5"]
    assert main([*args, "--corpus", str(_corpus(tmp_path)), "--out", str(out)]) == 0
    return results


def _assert_clean_exit_2(code: int, capsys: pytest.CaptureFixture[str], expected: str) -> None:
    captured = capsys.readouterr()
    assert code == 2
    assert expected in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


# --- the output is a link loop -----------------------------------------------


def test_corpus_validate_out_loop_is_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 1 is this command's "corpus has findings" code, so the traceback
    # was also read as a findings result.
    loop = _loop(tmp_path / "m")
    code = main(["corpus", "validate", str(_corpus(tmp_path)), "--out", str(loop)])
    _assert_clean_exit_2(code, capsys, f"failed to write {loop}")


def test_sweep_run_out_loop_is_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    loop = _loop(tmp_path / "m")
    args = ["sweep", "run", "--provider", "hash", "--queries", "5"]
    code = main([*args, "--corpus", str(_corpus(tmp_path)), "--out", str(loop)])
    _assert_clean_exit_2(code, capsys, f"failed to write {loop}")


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_sweep_aggregate_out_loop_is_exit_2(
    fmt: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _results_dir(tmp_path)
    capsys.readouterr()
    loop = _loop(tmp_path / "m")
    code = main(
        ["sweep", "aggregate", "--results-dir", str(results), "--format", fmt, "--out", str(loop)]
    )
    _assert_clean_exit_2(code, capsys, f"failed to write {loop}")


@pytest.mark.parametrize("flag", ["--out-png", "--out-svg"])
def test_sweep_plot_out_loop_is_exit_2(
    flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The pre-flight refuses the loop before matplotlib is imported, so this
    # needs no plotting extra.
    results = _results_dir(tmp_path)
    capsys.readouterr()
    loop = _loop(tmp_path / "m")
    code = main(["sweep", "plot", "--results-dir", str(results), flag, str(loop)])
    _assert_clean_exit_2(code, capsys, "failed to write plot")


@pytest.mark.parametrize("loop_flag", ["--out-png", "--out-svg"])
def test_sweep_plot_with_both_outputs_and_one_a_loop_is_exit_2(
    loop_flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # With two outputs `render_pareto` compares them to each other. A
    # `RuntimeError` from that comparison is what the CLI reports as
    # "matplotlib missing" at exit 3.
    results = _results_dir(tmp_path)
    capsys.readouterr()
    loop = _loop(tmp_path / "m")
    other_flag = "--out-svg" if loop_flag == "--out-png" else "--out-png"
    other = tmp_path / "m" / "chart"
    code = main(
        ["sweep", "plot", "--results-dir", str(results), loop_flag, str(loop)]
        + [other_flag, str(other)]
    )
    _assert_clean_exit_2(code, capsys, "failed to write plot")
    assert not other.exists()


def test_render_pareto_with_a_loop_output_raises_oserror_not_runtimeerror(tmp_path: Path) -> None:
    # Called directly, so the comparison inside `render_pareto` is reached
    # without the CLI's own check in front of it.
    from emb_shootout.sweep import SweepResult

    results = _results_dir(tmp_path)
    loaded = [SweepResult.from_dict(json.loads((results / "hash.json").read_text("utf-8")))]
    loop = _loop(tmp_path / "m")
    with pytest.raises(OSError, match="symbolic links"):
        plot.render_pareto(loaded, out_png=loop, out_svg=tmp_path / "m" / "chart")


# --- a result file is a link loop --------------------------------------------


@pytest.mark.parametrize("command", ["aggregate", "plot"])
def test_a_loop_among_the_result_files_is_exit_2(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _results_dir(tmp_path)
    capsys.readouterr()
    loop = _loop(results, "l.json")
    out = tmp_path / "out"
    flag = "--out" if command == "aggregate" else "--out-png"
    code = main(["sweep", command, "--results-dir", str(results), flag, str(out)])
    _assert_clean_exit_2(code, capsys, f"failed to read {loop}")
    assert not out.exists()


# --- the comparisons themselves ----------------------------------------------


def test_resolve_or_absolute_returns_a_loop_by_name(tmp_path: Path) -> None:
    loop = _loop(tmp_path / "m")
    assert resolve_or_absolute(loop) == Path(os.path.abspath(loop))


def test_same_file_with_a_loop_does_not_raise(tmp_path: Path) -> None:
    loop = _loop(tmp_path / "m")
    real = tmp_path / "real"
    real.write_text("x", encoding="utf-8")
    assert cli._same_file(loop, real) is False
    assert cli._same_file(real, loop) is False
    assert cli._same_file(loop, tmp_path / "m" / "." / "loop") is True


def test_is_result_input_with_a_loop_does_not_raise(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    real = results / "hash.json"
    real.write_text("{}", encoding="utf-8")
    inside = _loop(results, "l.json")
    outside = _loop(tmp_path / "m")
    files = sorted(results.glob("*.json"))
    assert inside in files
    assert cli._is_result_input(outside, files, results) is False
    # A loop the glob found is still one of the inputs, by name.
    assert cli._is_result_input(inside, files, results) is True
    assert cli._is_result_input(tmp_path / "out.md", files, results) is False


def test_fold_to_one_file_with_a_loop_does_not_raise(tmp_path: Path) -> None:
    loop = _loop(tmp_path / "m")
    assert plot._fold_to_one_file(loop, tmp_path / "m" / "chart") is False
    assert plot._fold_to_one_file(tmp_path / "m" / "chart", loop) is False
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["loop"]


def test_corpus_and_out_naming_one_loop_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = _loop(tmp_path / "m")
    code = main(["corpus", "validate", str(loop), "--out", str(loop)])
    _assert_clean_exit_2(code, capsys, "it is the corpus being validated")


# --- controls: green against the unfixed code --------------------------------


def test_control_corpus_build_out_loop_was_already_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # `corpus build` has no same-file comparison in front of its write.
    loop = _loop(tmp_path / "m")
    code = main(["corpus", "build", "--module", "json", "--out", str(loop)])
    _assert_clean_exit_2(code, capsys, f"failed to write {loop}")


def test_control_a_symlink_to_the_corpus_is_still_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = _corpus(tmp_path)
    before = corpus.read_bytes()
    link = tmp_path / "link"
    link.symlink_to(corpus)
    code = main(["corpus", "validate", str(corpus), "--out", str(link)])
    _assert_clean_exit_2(code, capsys, "it is the corpus being validated")
    assert corpus.read_bytes() == before


def test_control_a_symlink_to_a_result_is_still_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _results_dir(tmp_path)
    capsys.readouterr()
    before = (results / "hash.json").read_bytes()
    link = tmp_path / "latest"
    link.symlink_to(results / "hash.json")
    code = main(["sweep", "aggregate", "--results-dir", str(results), "--out", str(link)])
    assert code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert (results / "hash.json").read_bytes() == before


def test_control_resolve_or_absolute_resolves_an_ordinary_symlink(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.write_text("x", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(real)
    assert resolve_or_absolute(link) == real.resolve()
    assert resolve_or_absolute(tmp_path / "missing") == (tmp_path / "missing").resolve()
