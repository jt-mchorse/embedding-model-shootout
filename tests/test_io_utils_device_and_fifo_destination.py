"""The atomic writers write straight through a device or a FIFO (#279).

Temp-file-plus-rename is wrong for a target that is neither a regular file
nor a directory. Measured on main (bbdb943, macOS, non-root):
`atomic_write_text`, `atomic_write_bytes`, `atomic_write_bytes_many` and
`check_writable` on `/dev/null` all raised `PermissionError(1, 'Operation not
permitted')` -- the temp file in `/dev` -- and the three writers on a FIFO
returned without error, left a regular file where the FIFO had been, and the
reader on the pipe received nothing. `Path.write_text`, the call the helpers
replaced, opens such a target and writes into it, so the lock is parity with
it.

No FIFO test here can hang the suite: the read end is opened non-blocking in
the test's own thread BEFORE the writer runs (so the writer's `open` finds a
reader and cannot block), the bytes are drained by a reader thread with a
deadline, and every join has a timeout.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from emb_shootout import io_utils, providers
from emb_shootout.cli import main
from emb_shootout.io_utils import (
    atomic_write_bytes,
    atomic_write_bytes_many,
    atomic_write_text,
    check_writable,
)
from tests.test_plot_output_format import _write_results
from tests.test_plot_output_preflight import _fake_writing_matplotlib
from tests.test_sweep_run_out_preflight import SENT, _CountingHash, _sweep

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX devices and FIFOs")

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is not available")
not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses file permission bits",
)

DEV_NULL = Path("/dev/null")
PAYLOAD = b"new\n"
JOIN_TIMEOUT = 10.0

WRITERS: dict[str, Callable[[Path], None]] = {
    "atomic_write_text": lambda p: atomic_write_text(p, "new\n"),
    "atomic_write_bytes": lambda p: atomic_write_bytes(p, PAYLOAD),
    "atomic_write_bytes_many": lambda p: atomic_write_bytes_many([(p, PAYLOAD)]),
    "write_text": lambda p: p.write_text("new\n", encoding="utf-8"),
}
ATOMIC = [name for name in WRITERS if name != "write_text"]


class _Pipe:
    """A FIFO with its read end already open, drained by a thread with a deadline."""

    def __init__(self, path: Path) -> None:
        self.path = path
        os.mkfifo(path)
        # Non-blocking, so this returns at once with no writer; and from here
        # on a writer's `open` has a reader and returns at once too.
        self._fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self._chunks: list[bytes] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        deadline = time.monotonic() + JOIN_TIMEOUT
        while time.monotonic() < deadline:
            stopping = self._stop.is_set()
            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                chunk = b""  # a writer is attached and has written nothing yet
            if chunk:
                self._chunks.append(chunk)
                continue
            if stopping:
                return  # asked to stop, and the pipe was empty after that
            time.sleep(0.01)

    def received(self) -> bytes:
        """Everything written to the FIFO up to now. Call after the writer returns."""
        self._stop.set()
        self._thread.join(JOIN_TIMEOUT)
        assert not self._thread.is_alive(), "the FIFO reader did not finish"
        return b"".join(self._chunks)

    def is_still_a_fifo(self) -> bool:
        return stat.S_ISFIFO(os.lstat(self.path).st_mode)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(JOIN_TIMEOUT)
        os.close(self._fd)


@pytest.fixture
def pipe(tmp_path: Path) -> Iterator[_Pipe]:
    p = _Pipe(tmp_path / "pipe")
    yield p
    p.close()


def _names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


# --- /dev/null ---------------------------------------------------------------


@pytest.mark.parametrize("writer", list(WRITERS))
def test_dev_null_is_written_through(writer: str) -> None:
    WRITERS[writer](DEV_NULL)
    assert stat.S_ISCHR(os.stat(DEV_NULL).st_mode)


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_symlink_to_dev_null_is_written_through(tmp_path: Path, writer: str) -> None:
    link = tmp_path / "out.json"
    link.symlink_to(DEV_NULL)
    WRITERS[writer](link)
    assert link.is_symlink()
    assert os.readlink(link) == str(DEV_NULL)
    assert _names(tmp_path) == ["out.json"]


@pytest.mark.parametrize("writer", ATOMIC)
def test_write_through_uses_no_temp_file_rename_fsync_chmod_or_mkdir(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbidden(name: str) -> Callable[..., None]:
        def _raise(*_args: object, **_kwargs: object) -> None:
            raise AssertionError(f"{name} was called for a device target")

        return _raise

    monkeypatch.setattr(io_utils, "_create_temp", _forbidden("_create_temp"))
    monkeypatch.setattr(io_utils.os, "replace", _forbidden("os.replace"))
    monkeypatch.setattr(io_utils.os, "fsync", _forbidden("os.fsync"))
    monkeypatch.setattr(io_utils.os, "chmod", _forbidden("os.chmod"))
    monkeypatch.setattr(Path, "mkdir", _forbidden("Path.mkdir"))
    WRITERS[writer](DEV_NULL)


# --- FIFO --------------------------------------------------------------------


@needs_fifo
@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_fifo_receives_the_bytes_and_stays_a_fifo(pipe: _Pipe, writer: str) -> None:
    WRITERS[writer](pipe.path)
    assert pipe.received() == PAYLOAD
    assert pipe.is_still_a_fifo()
    assert _names(pipe.path.parent) == ["pipe"]


@needs_fifo
@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_symlink_to_a_fifo_is_written_through(pipe: _Pipe, writer: str) -> None:
    link = pipe.path.parent / "out.json"
    link.symlink_to(pipe.path)
    WRITERS[writer](link)
    assert pipe.received() == PAYLOAD
    assert pipe.is_still_a_fifo()
    assert link.is_symlink()
    assert _names(pipe.path.parent) == ["out.json", "pipe"]


@needs_fifo
def test_the_text_writer_encodes_a_fifo_write_as_it_encodes_a_file(pipe: _Pipe) -> None:
    atomic_write_text(pipe.path, "café\n", encoding="latin-1")
    assert pipe.received() == b"caf\xe9\n"


@needs_fifo
@not_root
@pytest.mark.parametrize("writer", list(WRITERS))
def test_an_unwritable_fifo_raises_the_open_error_unchanged(pipe: _Pipe, writer: str) -> None:
    pipe.path.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        WRITERS[writer](pipe.path)
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(pipe.path)
    assert pipe.received() == b""
    assert pipe.is_still_a_fifo()


@needs_fifo
@not_root
@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_fifo_in_a_read_only_directory_is_still_written(tmp_path: Path, writer: str) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    p = _Pipe(locked / "pipe")
    locked.chmod(0o555)
    try:
        check_writable(p.path)
        WRITERS[writer](p.path)
        assert p.received() == PAYLOAD
        assert p.is_still_a_fifo()
    finally:
        locked.chmod(0o755)
        p.close()


# --- a socket: the open fails, and that error is the answer ------------------


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no unix sockets")
@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_socket_raises_the_open_error_and_stays_a_socket(writer: str) -> None:
    # A short directory: a unix socket path is capped near 100 bytes, and
    # pytest's tmp_path can be longer than that.
    with tempfile.TemporaryDirectory(prefix="s279") as d:
        path = Path(d) / "sock"
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(path))
            with pytest.raises(OSError, match=r"Errno") as excinfo:
                WRITERS[writer](path)
            assert not isinstance(excinfo.value, IsADirectoryError)
            assert stat.S_ISSOCK(os.lstat(path).st_mode)
            assert _names(Path(d)) == ["sock"]


# --- check_writable ----------------------------------------------------------


def test_check_writable_passes_dev_null_and_a_symlink_to_it(tmp_path: Path) -> None:
    check_writable(DEV_NULL)
    link = tmp_path / "out.json"
    link.symlink_to(DEV_NULL)
    check_writable(link)
    assert _names(tmp_path) == ["out.json"]


@needs_fifo
def test_check_writable_does_not_open_a_fifo_with_no_reader(tmp_path: Path) -> None:
    # Opening a FIFO for writing with no reader blocks, so the call runs in a
    # thread and the test asserts it came back.
    path = tmp_path / "pipe"
    os.mkfifo(path)
    errors: list[BaseException] = []

    def _call() -> None:
        try:
            check_writable(path)
        except BaseException as e:  # noqa: BLE001 - reported by the assert below
            errors.append(e)

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(JOIN_TIMEOUT)
    assert not thread.is_alive(), "check_writable blocked on a FIFO with no reader"
    assert errors == []
    assert stat.S_ISFIFO(os.lstat(path).st_mode)
    assert _names(tmp_path) == ["pipe"]


@needs_fifo
@not_root
def test_check_writable_refuses_an_unwritable_fifo_by_name(tmp_path: Path) -> None:
    path = tmp_path / "pipe"
    os.mkfifo(path)
    path.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        check_writable(path)
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(path)
    assert _names(tmp_path) == ["pipe"]


@needs_fifo
def test_check_writable_does_not_create_the_parent_machinery_for_a_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pipe"
    os.mkfifo(path)

    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("check_writable touched the parent for a FIFO target")

    monkeypatch.setattr(io_utils, "_create_temp", _forbidden)
    monkeypatch.setattr(Path, "mkdir", _forbidden)
    check_writable(path)


# --- the multi-file writer ---------------------------------------------------


@needs_fifo
def test_many_writes_a_fifo_and_a_regular_file_together(pipe: _Pipe) -> None:
    chart = pipe.path.parent / "chart.png"
    chart.write_bytes(b"old")
    atomic_write_bytes_many([(pipe.path, b"to the pipe"), (chart, b"to the file")])
    assert pipe.received() == b"to the pipe"
    assert pipe.is_still_a_fifo()
    assert chart.read_bytes() == b"to the file"
    assert _names(pipe.path.parent) == ["chart.png", "pipe"]


@needs_fifo
@pytest.mark.parametrize("fifo_first", [True, False])
def test_many_leaves_a_fifo_unwritten_when_another_item_fails_to_stage(
    pipe: _Pipe, fifo_first: bool
) -> None:
    here = pipe.path.parent
    chart = here / "chart.png"
    chart.write_bytes(b"old")
    blocker = here / "blocker"
    blocker.write_bytes(b"a file")
    bad = blocker / "chart.svg"  # its parent is a file: staging it fails
    items = [(pipe.path, b"to the pipe"), (chart, b"new"), (bad, b"never")]
    if not fifo_first:
        items = [items[1], items[0], items[2]]
    with pytest.raises(OSError, match=r"Errno"):
        atomic_write_bytes_many(items)
    assert pipe.received() == b""
    assert pipe.is_still_a_fifo()
    assert chart.read_bytes() == b"old"
    assert _names(here) == ["blocker", "chart.png", "pipe"]


# --- the CLI -----------------------------------------------------------------


def test_corpus_validate_out_dev_null_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"chunk_id": "c1", "text": "hello"}) + "\n", encoding="utf-8")
    assert main(["corpus", "validate", str(corpus), "--out", str(DEV_NULL)]) == 0
    assert "failed to write" not in capsys.readouterr().err


def test_sweep_run_out_dev_null_passes_the_preflight_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    SENT.clear()
    monkeypatch.setitem(providers.PROVIDER_REGISTRY, "hash", _CountingHash)
    assert _sweep(tmp_path, DEV_NULL) == 0
    assert SENT != []  # the preflight let the sweep run
    assert "failed to write" not in capsys.readouterr().err


def test_sweep_aggregate_out_dev_null_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _write_results(tmp_path)
    assert main(["sweep", "aggregate", "--results-dir", str(d), "--out", str(DEV_NULL)]) == 0
    assert "failed to write" not in capsys.readouterr().err


def test_sweep_plot_png_to_dev_null_still_writes_the_svg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_writing_matplotlib(monkeypatch)
    d = _write_results(tmp_path)
    svg = tmp_path / "pareto.svg"
    rc = main(
        [
            "sweep",
            "plot",
            "--results-dir",
            str(d),
            "--out-png",
            str(DEV_NULL),
            "--out-svg",
            str(svg),
        ]
    )
    assert rc == 0, capsys.readouterr().err
    assert svg.stat().st_size > 0


# --- controls: every other kind of target behaves as before ------------------


@pytest.mark.parametrize("writer", ATOMIC)
def test_control_a_regular_file_is_replaced_by_a_rename(tmp_path: Path, writer: str) -> None:
    path = tmp_path / "r.json"
    path.write_bytes(b"old\n")
    before = os.stat(path).st_ino
    held = path.open("rb")  # keeps the old inode alive, so its number is not reused
    try:
        WRITERS[writer](path)
        assert path.read_bytes() == PAYLOAD
        assert os.stat(path).st_ino != before  # a new file renamed in, not a write in place
    finally:
        held.close()
    assert _names(tmp_path) == ["r.json"]


@pytest.mark.parametrize("writer", ATOMIC)
def test_control_a_missing_target_is_created_with_its_parents(tmp_path: Path, writer: str) -> None:
    path = tmp_path / "a" / "b" / "r.json"
    WRITERS[writer](path)
    assert path.read_bytes() == PAYLOAD
    assert _names(path.parent) == ["r.json"]


@not_root
@pytest.mark.parametrize("writer", ATOMIC)
def test_control_a_read_only_file_is_still_refused(tmp_path: Path, writer: str) -> None:
    path = tmp_path / "r.json"
    path.write_bytes(b"old\n")
    path.chmod(0o444)
    try:
        with pytest.raises(PermissionError) as excinfo:
            WRITERS[writer](path)
        assert excinfo.value.errno == errno.EACCES
        with pytest.raises(PermissionError):
            check_writable(path)
        assert path.read_bytes() == b"old\n"
        assert _names(tmp_path) == ["r.json"]
    finally:
        path.chmod(0o644)


@pytest.mark.parametrize("writer", ATOMIC)
def test_control_a_directory_is_still_refused(tmp_path: Path, writer: str) -> None:
    path = tmp_path / "results"
    path.mkdir()
    with pytest.raises(OSError, match=r"Errno"):
        WRITERS[writer](path)
    with pytest.raises(IsADirectoryError):
        check_writable(path)
    assert path.is_dir()
    assert _names(tmp_path) == ["results"]


@pytest.mark.parametrize("writer", ATOMIC)
def test_control_a_parent_that_is_a_file_is_still_refused(tmp_path: Path, writer: str) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"a file")
    path = blocker / "r.json"
    with pytest.raises(OSError, match=r"Errno"):
        WRITERS[writer](path)
    with pytest.raises(OSError, match=r"Errno"):
        check_writable(path)
    assert blocker.read_bytes() == b"a file"
    assert _names(tmp_path) == ["blocker"]
