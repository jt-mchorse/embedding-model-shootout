"""With `--out /dev/stdout`, stdout carries the artifact and nothing else (#289).

#282 made `--out /dev/stdout` a destination. `corpus build`, `sweep run`,
`sweep aggregate` and `sweep plot` then printed their one-line status to
stdout after the artifact, at exit 0. Measured on 34bcb3a: `corpus validate`
reported 2 findings on the corpus `corpus build` had written there, the
`sweep run` and `sweep aggregate --format json` output was JSON followed by
text, and the SVG had a JSON line after `</svg>`.

Every command runs in a child process and its output is read as bytes from a
real pipe or a real file, so nothing depends on how the platform spells
`/dev/stdout` (a symlink chain through `/proc/self/fd/1` on Linux, a device
on macOS). Where the artifact is deterministic the expected value is the
bytes the same command writes to an ordinary `--out` file.

The chart is drawn by a stand-in for matplotlib, which the base install does
not have; what is under test is where the bytes and the status line go.

The `test_control_*` tests pass before and after: an ordinary file,
`/dev/null`, and `/dev/stderr` on its own pipe keep the status line on stdout.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from emb_shootout.sweep import SweepResult

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not os.path.exists("/dev/fd"),
    reason="needs POSIX descriptor aliases under /dev",
)

REPO = Path(__file__).resolve().parent.parent
TIMEOUT = 60.0
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"/>\n'
PNG = b"\x89PNG\r\n\x1a\nstand-in\n"

# argv[1] is a number of extra descriptors to open on stdout (3, 4, ...), for
# the `/dev/fd/3 3>&1` case; the rest is the command line.
_CHILD = r"""
import contextlib, os, sys

import emb_shootout.plot as plot
from emb_shootout import cli


class _Fig:
    def tight_layout(self, *a, **k): ...

    def savefig(self, fname, *a, **k):
        fname.write({"svg": SVG, "png": PNG}[k["format"]])


class _Ax:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Plt:
    def subplots(self, *a, **k):
        return _Fig(), _Ax()

    def close(self, *a, **k): ...

    def rc_context(self, *a, **k):
        return contextlib.nullcontext()


plot._import_matplotlib = lambda: _Plt()
for n in range(int(sys.argv[1])):
    os.dup2(1, 3 + n)
raise SystemExit(cli.main(sys.argv[2:]))
""".replace("SVG, ", f"{SVG!r}, ").replace("PNG}", f"{PNG!r}}}")


def _cli(
    args: list[str],
    *,
    cwd: Path,
    stdout: object = subprocess.PIPE,
    stderr: object = subprocess.PIPE,
    dup_stdout: int = 0,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603 - our own interpreter and CLI
        [sys.executable, "-B", "-c", _CHILD, str(dup_stdout), *args],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        stdin=subprocess.DEVNULL,
        stdout=stdout,  # type: ignore[arg-type]
        stderr=stderr,  # type: ignore[arg-type]
        timeout=TIMEOUT,
        check=False,
    )


def _ok(done: subprocess.CompletedProcess[bytes]) -> subprocess.CompletedProcess[bytes]:
    assert done.returncode == 0, (done.stderr or b"").decode()
    return done


@pytest.fixture
def work(tmp_path: Path) -> Path:
    """A directory holding `c.jsonl` (a small corpus) and `results/` (one result)."""
    _ok(_cli(["corpus", "build", "--module", "json", "--out", "c.jsonl"], cwd=tmp_path))
    (tmp_path / "results").mkdir()
    shutil.copy(REPO / "results" / "hash.json", tmp_path / "results" / "hash.json")
    return tmp_path


def _args(command: str, dest: str) -> list[str]:
    return {
        "corpus-build": ["corpus", "build", "--module", "json", "--out", dest],
        "sweep-run": [
            *("sweep", "run", "--provider", "hash", "--corpus", "c.jsonl"),
            *("--queries", "5", "--out", dest),
        ],
        "aggregate-markdown": ["sweep", "aggregate", "--results-dir", "results", "--out", dest],
        "aggregate-json": [
            *("sweep", "aggregate", "--results-dir", "results"),
            *("--format", "json", "--out", dest),
        ],
        "plot-svg": ["sweep", "plot", "--results-dir", "results", "--out-svg", dest],
        "plot-png": ["sweep", "plot", "--results-dir", "results", "--out-png", dest],
    }[command]


COMMANDS = [
    "corpus-build",
    "sweep-run",
    "aggregate-markdown",
    "aggregate-json",
    "plot-svg",
    "plot-png",
]
# What each command says when it is done, as it appears in the status line.
STATUS = {
    # The count itself is left out: how many members `json` documents is a
    # fact about the interpreter that built the corpus.
    "corpus-build": b'"chunk_count": ',
    "sweep-run": b"recall@5=",
    "aggregate-markdown": b"aggregated 1 results",
    "aggregate-json": b"aggregated 1 results",
    "plot-svg": b'"frontier_size": 1',
    "plot-png": b'"frontier_size": 1',
}


def _check_artifact(command: str, got: bytes, work: Path) -> None:
    """*got* is exactly what *command* writes to an ordinary file, and reads as its format."""
    if command == "sweep-run":
        # Carries measured latencies, so two runs differ: read it instead.
        result = SweepResult.from_dict(json.loads(got))
        assert result.n_queries == 5
        return
    ref = work / "reference"
    _ok(_cli(_args(command, str(ref)), cwd=work))
    assert got == ref.read_bytes()
    if command == "corpus-build":
        (work / "captured.jsonl").write_bytes(got)
        validated = _cli(["corpus", "validate", "captured.jsonl"], cwd=work)
        assert validated.returncode == 0, validated.stderr.decode()
        rows = got.count(b"\n")
        assert rows > 0
        assert validated.stdout == b"ok: captured.jsonl rows=%d valid=%d findings=0\n" % (
            rows,
            rows,
        )
    elif command == "aggregate-json":
        assert json.loads(got)["results"]
    elif command == "plot-svg":
        assert got == SVG
    elif command == "plot-png":
        assert got == PNG


# --- stdout is the destination -------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_piped_stdout_is_exactly_the_artifact(work: Path, command: str) -> None:
    done = _ok(_cli(_args(command, "/dev/stdout"), cwd=work))
    assert STATUS[command] not in done.stdout
    _check_artifact(command, done.stdout, work)
    assert STATUS[command] in done.stderr  # still reported, on the other stream


@pytest.mark.parametrize("command", COMMANDS)
def test_redirected_stdout_is_exactly_the_artifact(work: Path, command: str) -> None:
    captured = work / "captured.out"
    with captured.open("wb") as fh:
        done = _ok(_cli(_args(command, "/dev/stdout"), cwd=work, stdout=fh))
    got = captured.read_bytes()
    assert STATUS[command] not in got
    _check_artifact(command, got, work)
    assert STATUS[command] in done.stderr


@pytest.mark.parametrize("spelling", ["/dev/fd/1", "a symlink to /dev/stdout", "/dev/fd/3 3>&1"])
@pytest.mark.parametrize("command", ["corpus-build", "aggregate-json"])
def test_any_name_for_the_stdout_stream_counts(work: Path, command: str, spelling: str) -> None:
    dest, dup = spelling, 0
    if spelling.startswith("a symlink"):
        (work / "link.out").symlink_to("/dev/stdout")
        dest = "link.out"
    elif spelling.startswith("/dev/fd/3"):
        dest, dup = "/dev/fd/3", 1
    done = _ok(_cli(_args(command, dest), cwd=work, dup_stdout=dup))
    assert STATUS[command] not in done.stdout
    _check_artifact(command, done.stdout, work)
    assert STATUS[command] in done.stderr


def test_plot_with_one_chart_on_stdout_and_one_in_a_file(work: Path) -> None:
    args = [*_args("plot-svg", "/dev/stdout"), "--out-png", "chart.png"]
    done = _ok(_cli(args, cwd=work))
    assert done.stdout == SVG
    assert (work / "chart.png").read_bytes() == PNG
    assert json.loads(done.stderr)["png"] == "chart.png"


def test_the_real_svg_on_stdout_is_well_formed(work: Path) -> None:
    pytest.importorskip("matplotlib")
    import xml.etree.ElementTree as ET

    done = subprocess.run(  # noqa: S603 - our own interpreter and CLI
        [sys.executable, "-B", "-m", "emb_shootout.cli", *_args("plot-svg", "/dev/stdout")],
        cwd=work,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode()
    assert ET.fromstring(done.stdout).tag.endswith("svg")


# --- controls: green before and after ----------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_control_an_ordinary_file_keeps_the_status_line_on_stdout(work: Path, command: str) -> None:
    done = _ok(_cli(_args(command, "ordinary"), cwd=work))
    assert STATUS[command] in done.stdout
    assert done.stdout.count(b"\n") == 1
    assert STATUS[command] not in done.stderr


@pytest.mark.parametrize("command", ["corpus-build", "aggregate-json"])
def test_control_dev_null_keeps_the_status_line_on_stdout(work: Path, command: str) -> None:
    done = _ok(_cli(_args(command, "/dev/null"), cwd=work))
    assert STATUS[command] in done.stdout
    assert done.stdout.count(b"\n") == 1


@pytest.mark.parametrize("command", ["corpus-build", "aggregate-json"])
def test_control_dev_stderr_on_its_own_pipe_keeps_the_status_line_on_stdout(
    work: Path, command: str
) -> None:
    # A descriptor alias, but not the stream stdout is on: the artifact goes
    # to stderr's pipe and stdout still gets the one status line.
    done = _ok(_cli(_args(command, "/dev/stderr"), cwd=work))
    assert STATUS[command] in done.stdout
    assert done.stdout.count(b"\n") == 1
    ref = work / "reference"
    _ok(_cli(_args(command, str(ref)), cwd=work))
    assert done.stderr == ref.read_bytes()
