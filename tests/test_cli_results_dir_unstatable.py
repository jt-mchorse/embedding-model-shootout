"""A `--results-dir` the platform cannot stat is "not a directory" at exit 2 (#290).

`sweep aggregate` and `sweep plot` asked `results_dir.is_dir()` bare. Before
Python 3.13 `Path.is_dir` re-raises every `OSError` outside a short list, so
a component too long to stat, or a path under a directory the user may not
search, was a traceback at exit 1 where a missing directory was the usage
error at exit 2. Measured on 34bcb3a under Python 3.11.14 and 3.12.12:
`--results-dir <300 x "a">` ended in `OSError: [Errno 63] File name too
long`. #286 fixed the same thing for `--out`; these two sites were not in it.

Nothing here asks which interpreter is running. The child-process tests state
the outcome for a real over-long or unsearchable path, which newer
interpreters already produced. The in-process tests make the stat raise, so
they describe the unfixed code on every interpreter.

The `test_control_*` tests pass before and after.
"""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from emb_shootout import cli

REPO = Path(__file__).resolve().parent.parent
TIMEOUT = 60.0
LONG = "a" * 300  # longer than one path component may be on the usual filesystems

COMMANDS = {
    "aggregate": lambda results_dir: [
        *("sweep", "aggregate", "--results-dir", results_dir, "--out", "out.md")
    ],
    "plot": lambda results_dir: [
        *("sweep", "plot", "--results-dir", results_dir, "--out-png", "out.png")
    ],
}


def _cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - our own interpreter and CLI
        [sys.executable, "-B", "-m", "emb_shootout.cli", *args],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )


def _assert_not_a_directory(done: subprocess.CompletedProcess[str], results_dir: str) -> None:
    assert "Traceback" not in done.stderr, done.stderr
    assert done.returncode == 2, done.stderr
    assert done.stderr == f"{results_dir} is not a directory\n"
    assert done.stdout == ""


# --- a real path the platform refuses to stat -----------------------------------


@pytest.mark.parametrize(
    "results_dir",
    [LONG, f"{LONG}/sub", f"results/{LONG}"],
    ids=["long", "long/sub", "results/long"],
)
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_an_over_long_results_dir_is_not_a_directory(
    tmp_path: Path, command: str, results_dir: str
) -> None:
    (tmp_path / "results").mkdir()
    done = _cli(COMMANDS[command](results_dir), tmp_path)
    _assert_not_a_directory(done, results_dir)
    assert os.listdir(tmp_path) == ["results"]  # nothing was written


@pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a directory this user may not search",
)
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_a_results_dir_under_an_unsearchable_directory_is_not_a_directory(
    tmp_path: Path, command: str
) -> None:
    locked = tmp_path / "locked"
    (locked / "results").mkdir(parents=True)
    locked.chmod(0o000)
    try:
        done = _cli(COMMANDS[command]("locked/results"), tmp_path)
    finally:
        locked.chmod(0o700)
    _assert_not_a_directory(done, "locked/results")


# --- the stat raises, whatever the interpreter does with a real path -------------


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENAMETOOLONG, "File name too long"),
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
    ],
    ids=["ENAMETOOLONG", "EACCES", "EIO"],
)
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_an_oserror_from_the_stat_is_not_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    error: OSError,
) -> None:
    target = tmp_path / "results"
    real_is_dir = Path.is_dir

    def is_dir(self: Path, *args: object, **kwargs: object) -> bool:
        if self == target:
            raise error
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.chdir(tmp_path)
    assert cli.main(COMMANDS[command](str(target))) == 2
    captured = capsys.readouterr()
    assert captured.err == f"{target} is not a directory\n"
    assert captured.out == ""


# --- controls: green before and after ------------------------------------------


@pytest.mark.parametrize("results_dir", ["missing", "missing/sub", "a-file", "a-file/sub"])
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_control_a_missing_or_non_directory_results_dir(
    tmp_path: Path, command: str, results_dir: str
) -> None:
    (tmp_path / "a-file").write_text("not a directory\n", encoding="utf-8")
    done = _cli(COMMANDS[command](results_dir), tmp_path)
    _assert_not_a_directory(done, results_dir)


def test_control_a_real_results_dir_still_aggregates(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    shutil.copy(REPO / "results" / "hash.json", tmp_path / "results" / "hash.json")
    done = _cli(COMMANDS["aggregate"]("results"), tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "aggregated 1 results → out.md\n"
    assert (tmp_path / "out.md").read_text(encoding="utf-8").startswith("|")


def test_control_an_empty_results_dir_is_reported_as_empty(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    for command in sorted(COMMANDS):
        done = _cli(COMMANDS[command]("results"), tmp_path)
        assert done.returncode == 2
        assert done.stderr == "no result JSON files found under results\n"
