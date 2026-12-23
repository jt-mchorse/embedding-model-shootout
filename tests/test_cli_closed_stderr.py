"""With stderr closed (`2>&-`), the CLI behaves as it does under `2>/dev/null` (#293).

Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup.
Measured on e529e40: every command crashed with `AttributeError` at its first
`sys.stderr.write`, at exit 1 with no message. `corpus build --module json
--module <typo> --out /dev/stdout` crashed at the "skipped module" warning,
before the write, so the corpus on stdout was 0 bytes; `corpus validate` lost
its totals row; `sweep plot` without matplotlib exited 1 instead of 3; an
argparse usage error printed its `usage:` line on stdout; and the writer's
temp file was opened on descriptor 2.

Every row runs twice in a real child process, once with `stderr=DEVNULL` and
once with descriptor 2 closed before `exec`, each in its own copy of the same
working directory. Stdout (as bytes), every `--out` file and the exit code
must be equal. `sweep run` output carries timings, so it is compared with the
timings removed.

The `test_control_*` tests and `test_the_child_really_starts_without_a_stderr`
pass before and after the fix.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from emb_shootout import cli, io_utils

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="closes descriptor 2 in the child with preexec_fn"
)

REPO = Path(__file__).resolve().parent.parent
TIMEOUT = 120.0

# The two ways the CLI is started: `python -m emb_shootout.cli`, and what the
# `emb-shootout` console script does (import `main`, exit with its result).
ENTRIES = {
    "module": ["-m", "emb_shootout.cli"],
    "script": ["-c", "import sys; from emb_shootout.cli import main; sys.exit(main())"],
}


def _env(seed: Path) -> dict[str, str]:
    # `seed/block` holds a `matplotlib.py` that raises ImportError, so `sweep
    # plot` takes its "matplotlib missing" exit on every host, as it does in CI.
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(seed / "block"), str(REPO)]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _close_stderr() -> None:
    os.close(2)


def _run(
    py_args: list[str], argv: list[str], cwd: Path, seed: Path, *, closed: bool
) -> tuple[int, bytes]:
    """Run a child with stderr on the null device, or with descriptor 2 closed."""
    kwargs: dict = {"preexec_fn": _close_stderr} if closed else {"stderr": subprocess.DEVNULL}
    proc = subprocess.run(
        [sys.executable, *py_args, *argv],
        stdout=subprocess.PIPE,
        cwd=cwd,
        env=_env(seed),
        timeout=TIMEOUT,
        check=False,
        **kwargs,
    )
    return proc.returncode, proc.stdout


@pytest.fixture(scope="module")
def seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with a corpus, a corpus with findings, and one result file."""
    root = tmp_path_factory.mktemp("seed293")
    (root / "block").mkdir()
    (root / "block" / "matplotlib.py").write_text(
        'raise ImportError("matplotlib is hidden from this test")\n', encoding="utf-8"
    )
    work = root / "work"
    (work / "R").mkdir(parents=True)
    for argv in (
        ["corpus", "build", "--module", "json", "--out", "c.jsonl"],
        ["sweep", "run", "--provider", "hash", "--corpus", "c.jsonl", "--queries", "10"]
        + ["--out", "R/hash.json"],
    ):
        subprocess.run(
            [sys.executable, "-m", "emb_shootout.cli", *argv],
            cwd=work,
            env=_env(root),
            capture_output=True,
            timeout=TIMEOUT,
            check=True,
        )
    rows = (work / "c.jsonl").read_text(encoding="utf-8").splitlines()
    (work / "bad.jsonl").write_text(
        "\n".join([*rows[:3], "{not json", rows[0]]) + "\n", encoding="utf-8"
    )
    return root


def _both(
    seed: Path, tmp_path: Path, entry: str, argv: list[str], outs: tuple[str, ...]
) -> tuple[tuple[int, bytes, dict], tuple[int, bytes, dict]]:
    """(exit, stdout, {out file: bytes or None}) under DEVNULL and under a closed fd 2."""
    observed = []
    for closed in (False, True):
        cwd = tmp_path / ("closed" if closed else "devnull")
        shutil.copytree(seed / "work", cwd)
        rc, out = _run(ENTRIES[entry], argv, cwd, seed, closed=closed)
        files = {o: (cwd / o).read_bytes() if (cwd / o).exists() else None for o in outs}
        observed.append((rc, out, files))
    return observed[0], observed[1]


_BUILD_TYPO = ["corpus", "build", "--module", "json", "--module", "nosuchmod_xyz", "--out"]
_AGG = ["sweep", "aggregate", "--results-dir", "R"]
_PLOT = ["sweep", "plot", "--results-dir", "R"]

# (id, argv, --out files to compare, exit code under a healthy stderr)
ROWS: list[tuple[str, list[str], tuple[str, ...], int]] = [
    # The issue's table.
    ("build-typo-stdout", [*_BUILD_TYPO, "/dev/stdout"], (), 0),
    ("build-stdout", ["corpus", "build", "--module", "json", "--out", "/dev/stdout"], (), 0),
    ("aggregate-md-stdout", [*_AGG, "--out", "/dev/stdout"], (), 0),
    ("aggregate-json-stdout", [*_AGG, "--format", "json", "--out", "/dev/stdout"], (), 0),
    ("validate-bad", ["corpus", "validate", "bad.jsonl"], (), 1),
    ("plot-no-matplotlib", [*_PLOT, "--out-svg", "o.svg"], ("o.svg",), 3),
    # The same diagnostics with an ordinary destination, and the other exits.
    ("build-typo-file", [*_BUILD_TYPO, "o.jsonl"], ("o.jsonl",), 0),
    (
        "build-all-typo",
        ["corpus", "build", "--module", "nosuchmod_xyz", "--out", "o.jsonl"],
        ("o.jsonl",),
        2,
    ),
    ("aggregate-missing-dir", ["sweep", "aggregate", "--results-dir", "nope"], (), 2),
    ("validate-bad-out", ["corpus", "validate", "bad.jsonl", "--out", "o.txt"], ("o.txt",), 1),
    ("validate-missing", ["corpus", "validate", "nope.jsonl"], (), 2),
    ("run-missing-corpus", ["sweep", "run", "--provider", "hash", "--corpus", "nope.jsonl"], (), 2),
    ("plot-stdout", [*_PLOT, "--out-svg", "/dev/stdout"], (), 3),
    ("plot-no-destination", _PLOT, (), 2),
    # argparse's own writes: with no stderr the usage line went to stdout.
    ("usage-unknown-flag", ["corpus", "build", "--nosuchflag"], (), 2),
    ("usage-no-subcommand", [], (), 2),
]

# Already identical with stderr closed on unfixed code: nothing is written to
# stderr (`validate --json` reports its findings in the JSON), or the one
# status line goes to stdout (`aggregate --out file`).
CONTROL_ROWS: list[tuple[str, list[str], tuple[str, ...], int]] = [
    ("validate-ok", ["corpus", "validate", "c.jsonl"], (), 0),
    ("validate-bad-json", ["corpus", "validate", "bad.jsonl", "--json"], (), 1),
    ("validate-ok-out", ["corpus", "validate", "c.jsonl", "--out", "o.txt"], ("o.txt",), 0),
    ("aggregate-md-file", [*_AGG, "--out", "o.md"], ("o.md",), 0),
    ("help", ["--help"], (), 0),
]


def _params(rows: list) -> list:
    return [
        pytest.param(entry, argv, outs, rc, id=f"{entry}-{name}")
        for entry in ENTRIES
        for name, argv, outs, rc in rows
    ]


def _assert_same(devnull: tuple, closed: tuple, expected_rc: int) -> None:
    assert devnull[0] == expected_rc, "the row itself changed: exit code under 2>/dev/null"
    assert closed[0] == devnull[0], "exit code differs with stderr closed"
    assert closed[1] == devnull[1], "stdout differs with stderr closed"
    assert closed[2] == devnull[2], "an --out file differs with stderr closed"


@pytest.mark.parametrize(("entry", "argv", "outs", "expected_rc"), _params(ROWS))
def test_closed_stderr_matches_dev_null(
    seed: Path, tmp_path: Path, entry: str, argv: list[str], outs: tuple[str, ...], expected_rc: int
) -> None:
    devnull, closed = _both(seed, tmp_path, entry, argv, outs)
    _assert_same(devnull, closed, expected_rc)


@pytest.mark.parametrize(("entry", "argv", "outs", "expected_rc"), _params(CONTROL_ROWS))
def test_control_rows_that_write_nothing_to_stderr(
    seed: Path, tmp_path: Path, entry: str, argv: list[str], outs: tuple[str, ...], expected_rc: int
) -> None:
    devnull, closed = _both(seed, tmp_path, entry, argv, outs)
    _assert_same(devnull, closed, expected_rc)


def _without_timings(raw: bytes) -> dict:
    result = json.loads(raw)
    assert set(result.pop("embed_latency_ms")) == {"corpus_total", "query_p50", "query_p95"}
    return result


_RUN = ["sweep", "run", "--provider", "hash", "--corpus", "c.jsonl", "--queries", "10", "--out"]


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_sweep_run_to_stdout_with_stderr_closed(seed: Path, tmp_path: Path, entry: str) -> None:
    """The status line goes to stderr here (#289), so the command used to crash after the write."""
    devnull, closed = _both(seed, tmp_path, entry, [*_RUN, "/dev/stdout"], ())
    assert (devnull[0], closed[0]) == (0, 0)
    assert _without_timings(closed[1]) == _without_timings(devnull[1])


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_control_sweep_run_to_a_file(seed: Path, tmp_path: Path, entry: str) -> None:
    """With an ordinary destination the status line is on stdout; no stderr write."""
    devnull, closed = _both(seed, tmp_path, entry, [*_RUN, "o.json"], ("o.json",))
    assert (devnull[0], closed[0]) == (0, 0)
    assert closed[1] == devnull[1]
    assert _without_timings(closed[2]["o.json"]) == _without_timings(devnull[2]["o.json"])


def test_the_corpus_reaches_stdout_when_a_module_is_skipped(seed: Path, tmp_path: Path) -> None:
    """The issue's worst row, against an absolute value: stdout is the corpus, not 0 bytes."""
    _devnull, closed = _both(seed, tmp_path, "module", [*_BUILD_TYPO, "/dev/stdout"], ())
    assert closed[0] == 0
    assert closed[1] == (seed / "work" / "c.jsonl").read_bytes()
    assert closed[1] != b""


@pytest.mark.skipif(not os.path.exists("/dev/stderr"), reason="needs /dev/stderr")
def test_out_dev_stderr_with_stderr_closed_is_discarded(seed: Path, tmp_path: Path) -> None:
    """`--out /dev/stderr 2>/dev/null` discards the report at exit 0; so does `2>&-`."""
    argv = ["corpus", "validate", "c.jsonl", "--out", "/dev/stderr"]
    devnull, closed = _both(seed, tmp_path, "module", argv, ())
    _assert_same(devnull, closed, 0)


def test_the_child_really_starts_without_a_stderr(seed: Path, tmp_path: Path) -> None:
    """`_run(closed=True)` is what every row rests on: check it does what it says."""
    program = "import os, sys\nprint(sys.stderr is None)\nos.fstat(2)\n"
    with_stderr = _run(["-c", program], [], tmp_path, seed, closed=False)
    without = _run(["-c", program], [], tmp_path, seed, closed=True)
    assert with_stderr == (0, b"False\n")
    assert without == (1, b"True\n")  # `os.fstat(2)` raised: the descriptor is closed


# Reports, on stdout, the descriptor of each file the command creates and what
# descriptor 2 is at that moment, then the state `main` leaves behind.
_DESCRIPTOR_PROBE = r"""
import os, sys

from emb_shootout import cli

real_open = os.open


def fd2():
    try:
        on_null = os.path.samestat(os.fstat(2), os.stat(os.devnull))
    except OSError:
        return "closed"
    return "null" if on_null else "other"


def spy(path, flags, *args, **kwargs):
    fd = real_open(path, flags, *args, **kwargs)
    if flags & os.O_CREAT:
        os.write(1, f"created-fd={fd} fd2={fd2()} stderr={type(sys.stderr).__name__}\n".encode())
    return fd


os.open = spy
rc = cli.main(sys.argv[1:])
os.open = real_open
os.write(1, f"rc={rc} fd2={fd2()} stderr={type(sys.stderr).__name__}\n".encode())
"""


def _probe(seed: Path, tmp_path: Path, *, closed: bool) -> list[str]:
    cwd = tmp_path / ("closed" if closed else "devnull")
    shutil.copytree(seed / "work", cwd)
    argv = ["corpus", "validate", "c.jsonl", "--out", "o.txt"]
    rc, out = _run(["-c", _DESCRIPTOR_PROBE], argv, cwd, seed, closed=closed)
    assert rc == 0
    assert (cwd / "o.txt").read_bytes().startswith(b"ok: ")
    return out.decode("ascii").splitlines()


def test_no_output_file_is_opened_on_descriptor_2(seed: Path, tmp_path: Path) -> None:
    """With descriptor 2 closed the writer's temp file was given descriptor 2."""
    lines = _probe(seed, tmp_path, closed=True)
    created = [line for line in lines if line.startswith("created-fd=")]
    assert created, "the probe saw no file being created"
    for line in created:
        assert not line.startswith("created-fd=2 ")
        # While the command runs, descriptor 2 is the null device.
        assert line.endswith(" fd2=null stderr=_DiscardingStream")
    # Both are put back when `main` returns, for a program that calls it in process.
    assert lines[-1] == "rc=0 fd2=closed stderr=NoneType"


def test_control_descriptor_probe_with_stderr_on_dev_null(seed: Path, tmp_path: Path) -> None:
    lines = _probe(seed, tmp_path, closed=False)
    created = [line for line in lines if line.startswith("created-fd=")]
    assert created
    for line in created:
        assert not line.startswith("created-fd=2 ")
        assert line.endswith(" fd2=null stderr=TextIOWrapper")
    # A stderr that exists is left exactly as it was.
    assert lines[-1] == "rc=0 fd2=null stderr=TextIOWrapper"


# What the helper does to descriptors, without the CLI around it.
_HELPER_PROBE = r"""
import json, os, sys, tempfile

from emb_shootout.io_utils import stderr_or_discard

seen = {}


def state(fd):
    try:
        return os.path.samestat(os.fstat(fd), os.stat(os.devnull))
    except OSError:
        return None  # closed


with stderr_or_discard():
    with tempfile.TemporaryFile() as opened:
        seen["opened_on"] = opened.fileno()
    seen["during"] = state(2)
    if len(sys.argv) > 1:  # the block points descriptor 2 at a file of its own
        fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o600)
        os.dup2(fd, 2)
        os.close(fd)
seen["after"] = state(2)
seen["stdin_after"] = state(0)
if len(sys.argv) > 1:
    seen["still_the_file"] = os.path.samestat(os.fstat(2), os.stat(sys.argv[1]))
print(json.dumps(seen))
"""


def _helper_probe(tmp_path: Path, closed: tuple[int, ...], *argv: str) -> dict:
    def close() -> None:
        for fd in closed:
            os.close(fd)

    proc = subprocess.run(
        [sys.executable, "-c", _HELPER_PROBE, *argv],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=TIMEOUT,
        check=True,
        preexec_fn=close,
    )
    return json.loads(proc.stdout)


def test_helper_occupies_a_closed_descriptor_2_and_releases_it(tmp_path: Path) -> None:
    seen = _helper_probe(tmp_path, (2,))
    assert seen["opened_on"] != 2
    assert (seen["during"], seen["after"]) == (True, None)


def test_helper_with_descriptors_0_and_2_closed_leaves_0_closed(tmp_path: Path) -> None:
    """`os.open` returns 0 here, so the null device is moved to 2 and 0 is closed again."""
    seen = _helper_probe(tmp_path, (0, 2))
    assert seen["during"] is True
    assert seen["opened_on"] == 0  # still the lowest free number, and not 2
    assert (seen["after"], seen["stdin_after"]) == (None, None)


def test_helper_does_not_close_a_descriptor_2_the_block_pointed_elsewhere(tmp_path: Path) -> None:
    seen = _helper_probe(tmp_path, (2,), str(tmp_path / "elsewhere.log"))
    assert seen["during"] is True
    assert seen["still_the_file"] is True


def test_main_in_process_with_no_stderr_restores_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A caller whose `sys.stderr` is `None` gets the exit code, and `None` back."""
    monkeypatch.setattr(sys, "stderr", None)
    rc = cli.main(["corpus", "validate", str(tmp_path / "nope.jsonl")])
    assert rc == 2
    assert sys.stderr is None
    os.fstat(2)  # open before, and not closed by `main`
    monkeypatch.undo()
    out, err = capfd.readouterr()
    # Dropped, not redirected: nothing on stdout, and nothing on descriptor 2,
    # which is open here and so was not touched.
    assert (out, err) == ("", "")


def test_main_in_process_usage_error_with_no_stderr(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["corpus", "build", "--nosuchflag"])
    assert excinfo.value.code == 2
    assert sys.stderr is None
    monkeypatch.undo()
    assert capfd.readouterr() == ("", "")


def test_control_main_in_process_keeps_a_real_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `sys.stderr` that is a stream is used, and is the same object afterwards."""
    before = sys.stderr
    rc = cli.main(["corpus", "validate", str(tmp_path / "nope.jsonl")])
    assert rc == 2
    assert sys.stderr is before
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("corpus not found: ")


def test_helper_leaves_a_real_stderr_alone() -> None:
    before = sys.stderr
    with io_utils.stderr_or_discard():
        assert sys.stderr is before
    assert sys.stderr is before


def _write_then_fail() -> None:
    with io_utils.stderr_or_discard():
        assert sys.stderr.write("dropped\n") == len("dropped\n")
        raise KeyError("x")


def test_helper_restores_none_when_the_block_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(KeyError):
        _write_then_fail()
    assert sys.stderr is None
