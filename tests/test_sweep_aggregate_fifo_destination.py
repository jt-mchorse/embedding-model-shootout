"""`sweep aggregate --out <FIFO>` finishes: only a regular destination is read (#281).

Measured on 36cd2c2 (macOS, Python 3.12): with the FIFO's read end held open,
`sweep aggregate --results-dir <dir> --out <fifo>` was still running after 15
seconds for `--format markdown` and for `--format json`, and the reader had 0
bytes. The command read `--out` for the table markers (#145, D-011; #193)
before writing it, and opening a FIFO for reading blocks until a writer opens
it; the only writer was the command itself.

No test here can hang the suite. The end-to-end arms run the CLI in a
subprocess with a timeout, with the FIFO's read end opened non-blocking first
so the writer's `open` returns at once; the output is a few hundred bytes,
which a pipe buffers whole, so it is read after the process exits. The
in-process arms run in a daemon thread joined with a timeout.

The controls pin that a regular destination is handled exactly as before: the
marked region is replaced and the prose kept, and JSON is refused over a
marked markdown file.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from emb_shootout.cli import _existing_text, main
from emb_shootout.sweep import TABLE_BEGIN_MARKER, TABLE_END_MARKER
from tests.test_plot_output_format import _write_results

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX devices and FIFOs")

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is not available")

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_TIMEOUT = 15.0
JOIN_TIMEOUT = 10.0
FORMATS = ["markdown", "json"]


def _aggregate(results_dir: Path, out: Path | str, fmt: str) -> subprocess.CompletedProcess[bytes]:
    """The CLI in a subprocess. A hang raises `TimeoutExpired` and fails the test."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "emb_shootout.cli",
            "sweep",
            "aggregate",
            "--results-dir",
            str(results_dir),
            "--format",
            fmt,
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=CLI_TIMEOUT,
        check=False,
    )


def _drain(fd: int) -> bytes:
    """Everything buffered in the non-blocking read end *fd*."""
    chunks: list[bytes] = []
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _expected(results_dir: Path, tmp_path: Path, fmt: str) -> bytes:
    """What the same command writes to a new regular file."""
    plain = tmp_path / f"plain-{fmt}.out"
    argv = ["sweep", "aggregate", "--results-dir", str(results_dir), "--format", fmt]
    assert main([*argv, "--out", str(plain)]) == 0
    return plain.read_bytes()


def _in_thread(fn: Callable[[], object]) -> object:
    """*fn*'s result, or a failure if it has not returned within the timeout."""
    box: list[object] = []
    thread = threading.Thread(target=lambda: box.append(fn()), daemon=True)
    thread.start()
    thread.join(JOIN_TIMEOUT)
    assert not thread.is_alive(), "the call blocked"
    assert box, "the call raised"
    return box[0]


# --- the hang ----------------------------------------------------------------


@needs_fifo
@pytest.mark.parametrize("via_symlink", [False, True])
@pytest.mark.parametrize("fmt", FORMATS)
def test_aggregate_to_a_fifo_finishes_and_the_reader_gets_the_output(
    tmp_path: Path, fmt: str, via_symlink: bool
) -> None:
    d = _write_results(tmp_path)
    expected = _expected(d, tmp_path, fmt)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    out = fifo
    if via_symlink:
        out = tmp_path / "link"
        out.symlink_to(fifo)
    fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        proc = _aggregate(d, out, fmt)
        received = _drain(fd)
    finally:
        os.close(fd)
    assert proc.returncode == 0, proc.stderr
    assert received == expected
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)


@needs_fifo
def test_existing_text_does_not_open_a_fifo(tmp_path: Path) -> None:
    # No reader and no writer: a `read_text` here would block for good.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "link"
    link.symlink_to(fifo)
    assert _in_thread(lambda: _existing_text(fifo)) == ""
    assert _in_thread(lambda: _existing_text(link)) == ""


@needs_fifo
@pytest.mark.parametrize("fmt", FORMATS)
def test_aggregate_in_process_reaches_the_write_on_a_fifo(
    tmp_path: Path, fmt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The write is stubbed, so nothing here opens the FIFO unless the marker
    # read does -- and with no writer attached that read never returns.
    d = _write_results(tmp_path)
    expected = _expected(d, tmp_path, fmt)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    written: list[tuple[Path, str]] = []
    monkeypatch.setattr("emb_shootout.cli.atomic_write_text", lambda p, t: written.append((p, t)))
    argv = ["sweep", "aggregate", "--results-dir", str(d), "--format", fmt, "--out", str(fifo)]
    assert _in_thread(lambda: main(argv)) == 0
    assert [p for p, _ in written] == [fifo]
    assert written[0][1].encode("utf-8") == expected


_STDOUT_WRITER_STUB = """
import sys
import emb_shootout.cli as cli
cli.atomic_write_text = lambda path, text: sys.stdout.buffer.write(text.encode("utf-8"))
sys.exit(cli.main(sys.argv[1:]))
"""


@pytest.mark.parametrize("fmt", FORMATS)
def test_aggregate_to_dev_stdout_reaches_the_write(tmp_path: Path, fmt: str) -> None:
    # `/dev/stdout` is this subprocess's stdout pipe, and what the marker step
    # does with it differs by platform. On Linux it is a symlink into `/proc`
    # that re-opens the pipe, so the old `read_text` blocked on it exactly as
    # on a FIFO. On macOS opening it for reading is refused, which the old
    # `except OSError` absorbed, so this arm was green there before the fix.
    #
    # The writer is stubbed to print what it is handed. Writing `/dev/stdout`
    # itself is the writer's business and is not the same on both platforms
    # (#282); this pins only that the command gets as far as the write with
    # the whole output.
    d = _write_results(tmp_path)
    expected = _expected(d, tmp_path, fmt)
    argv = ["sweep", "aggregate", "--results-dir", str(d), "--format", fmt, "--out", "/dev/stdout"]
    proc = subprocess.run(
        [sys.executable, "-c", _STDOUT_WRITER_STUB, *argv],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=CLI_TIMEOUT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # The command's own "wrote ..." line follows on the same stream.
    assert proc.stdout.startswith(expected)


# --- what is and is not read -------------------------------------------------


def test_existing_text_reads_a_regular_file_and_a_symlink_to_one(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("prose\n", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(doc)
    assert _existing_text(doc) == "prose\n"
    assert _existing_text(link) == "prose\n"


def test_existing_text_is_empty_for_everything_else(tmp_path: Path) -> None:
    not_utf8 = tmp_path / "latin1.md"
    not_utf8.write_bytes(b"caf\xe9\n")
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    assert _existing_text(tmp_path / "missing.md") == ""
    assert _existing_text(tmp_path) == ""  # a directory
    assert _existing_text(Path("/dev/null")) == ""
    assert _existing_text(dangling) == ""
    assert _existing_text(not_utf8) == ""


def test_a_device_destination_is_never_opened_for_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Path] = []
    real = Path.read_text

    def recording(self: Path, *args: object, **kwargs: object) -> str:
        opened.append(self)
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", recording)
    d = _write_results(tmp_path)
    for fmt in FORMATS:
        argv = ["sweep", "aggregate", "--results-dir", str(d), "--format", fmt]
        assert main([*argv, "--out", "/dev/null"]) == 0
    assert Path("/dev/null") not in opened
    assert opened != []  # the result files were read through the same method


# --- controls: a regular destination is handled as before --------------------


def _marked_doc(tmp_path: Path) -> Path:
    doc = tmp_path / "benchmarks.md"
    doc.write_text(
        f"# Benchmarks\n\nintro prose\n\n{TABLE_BEGIN_MARKER}\nold table\n{TABLE_END_MARKER}\n"
        "\nclosing prose\n",
        encoding="utf-8",
    )
    return doc


@pytest.mark.parametrize("via_symlink", [False, True])
def test_control_a_marked_regular_file_keeps_its_prose(tmp_path: Path, via_symlink: bool) -> None:
    d = _write_results(tmp_path)
    doc = _marked_doc(tmp_path)
    out = doc
    if via_symlink:
        out = tmp_path / "link.md"
        out.symlink_to(doc)
    assert main(["sweep", "aggregate", "--results-dir", str(d), "--out", str(out)]) == 0
    text = doc.read_text(encoding="utf-8")
    assert text.startswith("# Benchmarks\n\nintro prose\n\n" + TABLE_BEGIN_MARKER)
    assert text.endswith(TABLE_END_MARKER + "\n\nclosing prose\n")
    assert "old table" not in text
    assert "| " in text  # the generated table is in the region


@pytest.mark.parametrize("via_symlink", [False, True])
def test_control_json_is_refused_over_a_marked_regular_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], via_symlink: bool
) -> None:
    d = _write_results(tmp_path)
    doc = _marked_doc(tmp_path)
    before = doc.read_bytes()
    out = doc
    if via_symlink:
        out = tmp_path / "link.md"
        out.symlink_to(doc)
    argv = ["sweep", "aggregate", "--results-dir", str(d), "--format", "json", "--out", str(out)]
    assert main(argv) == 2
    assert "refusing to write --format json" in capsys.readouterr().err
    assert doc.read_bytes() == before


def test_control_an_unmarked_regular_file_is_written_whole(tmp_path: Path) -> None:
    d = _write_results(tmp_path)
    scratch = tmp_path / "scratch.md"
    scratch.write_text("scratch notes\n", encoding="utf-8")
    assert main(["sweep", "aggregate", "--results-dir", str(d), "--out", str(scratch)]) == 0
    assert scratch.read_bytes() == _expected(d, tmp_path, "markdown")
