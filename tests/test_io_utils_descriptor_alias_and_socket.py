"""A descriptor alias is written through the descriptor, and a socket is refused (#282).

Two follow-ups to #280, both measured on main (36cd2c2, macOS, non-root).

1. `atomic_write_text("/dev/stdout", ...)` worked with stdout piped and failed
   with stdout redirected to a file: `os.stat("/dev/stdout")` reports what the
   descriptor is open on, so the target looked like a regular file and the
   temp file was attempted inside `/dev/fd` (`FileNotFoundError`). All three
   writers and `check_writable` did the same for `/dev/stderr`, `/dev/fd/3`
   and a symlink to `/dev/stdout`.
2. `check_writable` passed a bound unix socket that every writer then failed
   to open.

What these assert on Linux, which is what CI runs. There `/dev/stdout` is a
symlink through `/proc/self/fd/1` to the redirected file itself, so unfixed
code resolves the path and renames a new file over it. The shell's descriptor
then points at the old inode: the redirect tests that assert the bytes landed
in the file the descriptor is on, and the append tests that assert the first
line survived, are the ones that hold the fix there. No assertion depends on
how the platform spells the alias: every expected value is the content of the
file or pipe the descriptor was opened on.

Against the unfixed helper on macOS the piped cases and the pipe-descriptor
cases pass (that half already worked there), as do the three `test_control_*`
tests; every other test fails.

Nothing here can hang the suite. Every child process has a timeout, and every
in-process call on a pipe or a socket runs in a thread that is joined with a
deadline. Sockets are bound under a short `/tmp` directory: a unix socket path
is capped near 104 bytes on macOS and pytest's `tmp_path` can be longer.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from emb_shootout import io_utils, providers
from emb_shootout.io_utils import (
    atomic_write_bytes,
    atomic_write_bytes_many,
    atomic_write_text,
    check_writable,
)
from tests.test_sweep_run_out_preflight import SENT, _CountingHash, _sweep

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not os.path.exists("/dev/fd"),
    reason="needs POSIX descriptor aliases under /dev",
)

TIMEOUT = 30.0
PAYLOAD = b"new\n"

WRITERS: dict[str, Callable[[Path], None]] = {
    "atomic_write_text": lambda p: atomic_write_text(p, "new\n"),
    "atomic_write_bytes": lambda p: atomic_write_bytes(p, PAYLOAD),
    "atomic_write_bytes_many": lambda p: atomic_write_bytes_many([(p, PAYLOAD)]),
}

# One line of Python per writer, for a child process: `P` is the destination.
CHILD_CALLS = {
    "atomic_write_text": "atomic_write_text(P, 'new\\n')",
    "atomic_write_bytes": "atomic_write_bytes(P, b'new\\n')",
    "atomic_write_bytes_many": "atomic_write_bytes_many([(P, b'new\\n')])",
}
CHILD_PRELUDE = (
    "import sys\n"
    "from emb_shootout.io_utils import (atomic_write_text, atomic_write_bytes,\n"
    "    atomic_write_bytes_many, check_writable)\n"
    "P = sys.argv[1]\n"
)


def _within(fn: Callable[[], None]) -> None:
    """Run *fn* in a thread, fail if it has not returned by the deadline, re-raise its error."""
    errors: list[BaseException] = []

    def _call() -> None:
        try:
            fn()
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(TIMEOUT)
    assert not thread.is_alive(), "the call did not return before the deadline"
    if errors:
        raise errors[0]


def _child(
    body: str, dest: str, *, cwd: Path, stdout: object, pass_fds: tuple[int, ...] = ()
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603 - our own interpreter and script
        [sys.executable, "-c", CHILD_PRELUDE + body, dest],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=stdout,  # type: ignore[arg-type]
        stderr=subprocess.PIPE,
        pass_fds=pass_fds,
        timeout=TIMEOUT,
        check=False,
    )


def _names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


# --- /dev/stdout in a child process: piped, redirected, appended -------------


@pytest.mark.parametrize("writer", list(CHILD_CALLS))
def test_dev_stdout_redirected_to_a_file_lands_in_that_file(tmp_path: Path, writer: str) -> None:
    out = tmp_path / "o.txt"
    with out.open("wb") as fh:
        done = _child(CHILD_CALLS[writer], "/dev/stdout", cwd=tmp_path, stdout=fh)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == PAYLOAD
    assert _names(tmp_path) == ["o.txt"]  # no temp file, nothing renamed in beside it


@pytest.mark.parametrize("writer", list(CHILD_CALLS))
def test_dev_stdout_appended_to_a_file_keeps_the_line_already_there(
    tmp_path: Path, writer: str
) -> None:
    log = tmp_path / "log.txt"
    log.write_bytes(b"first\n")
    inode = os.stat(log).st_ino
    with log.open("ab") as fh:
        done = _child(CHILD_CALLS[writer], "/dev/stdout", cwd=tmp_path, stdout=fh)
    assert done.returncode == 0, done.stderr.decode()
    assert log.read_bytes() == b"first\n" + PAYLOAD
    assert os.stat(log).st_ino == inode  # written into, not replaced
    assert _names(tmp_path) == ["log.txt"]


@pytest.mark.parametrize("writer", list(CHILD_CALLS))
def test_dev_stdout_piped_reaches_the_pipe(tmp_path: Path, writer: str) -> None:
    done = _child(CHILD_CALLS[writer], "/dev/stdout", cwd=tmp_path, stdout=subprocess.PIPE)
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout == PAYLOAD
    assert _names(tmp_path) == []


def test_dev_stderr_redirected_to_a_file_lands_in_that_file(tmp_path: Path) -> None:
    err = tmp_path / "e.txt"
    with err.open("wb") as fh:
        done = subprocess.run(  # noqa: S603
            [sys.executable, "-c", CHILD_PRELUDE + CHILD_CALLS["atomic_write_text"], "/dev/stderr"],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=fh,
            timeout=TIMEOUT,
            check=False,
        )
    assert done.returncode == 0, err.read_text()
    assert err.read_bytes() == PAYLOAD


def test_a_write_to_dev_stdout_keeps_its_place_among_the_prints(tmp_path: Path) -> None:
    # stdout to a file is block-buffered: without the flush the helper's bytes
    # would land in front of a line printed before the call.
    out = tmp_path / "o.txt"
    body = "print('before')\n" + CHILD_CALLS["atomic_write_text"] + "\nprint('after')\n"
    with out.open("wb") as fh:
        done = _child(body, "/dev/stdout", cwd=tmp_path, stdout=fh)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == b"before\nnew\nafter\n"


def test_a_symlink_to_dev_stdout_is_written_through_the_descriptor(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    link = work / "out.json"
    link.symlink_to("/dev/stdout")
    out = tmp_path / "o.txt"
    with out.open("wb") as fh:
        done = _child(CHILD_CALLS["atomic_write_text"], str(link), cwd=tmp_path, stdout=fh)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == PAYLOAD
    assert link.is_symlink()
    assert os.readlink(link) == "/dev/stdout"
    assert _names(work) == ["out.json"]


def test_check_writable_passes_dev_stdout_however_it_is_redirected(tmp_path: Path) -> None:
    body = "check_writable(P)"
    out = tmp_path / "o.txt"
    with out.open("wb") as fh:
        redirected = _child(body, "/dev/stdout", cwd=tmp_path, stdout=fh)
    assert redirected.returncode == 0, redirected.stderr.decode()
    assert out.read_bytes() == b""  # a pre-flight writes nothing
    assert _names(tmp_path) == ["o.txt"]
    piped = _child(body, "/dev/stdout", cwd=tmp_path, stdout=subprocess.PIPE)
    assert piped.returncode == 0, piped.stderr.decode()
    assert piped.stdout == b""


def test_dev_fd_3_in_a_child_process_lands_in_the_file_it_is_open_on(tmp_path: Path) -> None:
    out = tmp_path / "o.txt"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        # `pass_fds` hands the child the same number, so the path is built from it.
        done = _child(
            "check_writable(P)\n" + CHILD_CALLS["atomic_write_text"],
            f"/dev/fd/{fd}",
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            pass_fds=(fd,),
        )
    finally:
        os.close(fd)
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout == b""
    assert out.read_bytes() == PAYLOAD
    assert _names(tmp_path) == ["o.txt"]


# --- /dev/fd/N in this process -----------------------------------------------


@pytest.fixture
def held(tmp_path: Path) -> Iterator[tuple[Path, int]]:
    """A file holding one line, and a write descriptor positioned after that line."""
    path = tmp_path / "held.txt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    os.write(fd, b"first\n")
    yield path, fd
    os.close(fd)


@pytest.mark.parametrize("writer", list(WRITERS))
def test_dev_fd_n_continues_at_the_descriptors_offset(held: tuple[Path, int], writer: str) -> None:
    path, fd = held
    inode = os.stat(path).st_ino
    alias = Path(f"/dev/fd/{fd}")
    check_writable(alias)
    WRITERS[writer](alias)
    assert path.read_bytes() == b"first\n" + PAYLOAD
    assert os.stat(path).st_ino == inode
    assert _names(path.parent) == ["held.txt"]
    os.write(fd, b"still open\n")  # the helper closed its duplicate, not ours
    assert path.read_bytes() == b"first\n" + PAYLOAD + b"still open\n"


@pytest.mark.skipif(not os.path.exists("/proc/self/fd"), reason="no /proc/self/fd (Linux only)")
@pytest.mark.parametrize("spelling", ["/proc/self/fd/{fd}", "/proc/{pid}/fd/{fd}"])
def test_the_proc_spellings_of_a_descriptor_behave_the_same(
    held: tuple[Path, int], spelling: str
) -> None:
    path, fd = held
    alias = Path(spelling.format(fd=fd, pid=os.getpid()))
    check_writable(alias)
    atomic_write_text(alias, "new\n")
    assert path.read_bytes() == b"first\n" + PAYLOAD
    assert _names(path.parent) == ["held.txt"]


@pytest.mark.parametrize("writer", list(WRITERS))
def test_dev_fd_n_on_a_pipe_reaches_the_read_end(writer: str) -> None:
    read_fd, write_fd = os.pipe()
    try:
        _within(lambda: WRITERS[writer](Path(f"/dev/fd/{write_fd}")))
        os.set_blocking(read_fd, False)
        assert os.read(read_fd, 100) == PAYLOAD
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_the_text_writer_encodes_a_descriptor_write_as_it_encodes_a_file(
    held: tuple[Path, int],
) -> None:
    path, fd = held
    atomic_write_text(f"/dev/fd/{fd}", "café\n", encoding="latin-1")
    assert path.read_bytes() == b"first\ncaf\xe9\n"


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_descriptor_write_uses_no_temp_file_rename_or_reopen(
    held: tuple[Path, int], writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, fd = held

    def _forbidden(name: str) -> Callable[..., None]:
        def _raise(*_args: object, **_kwargs: object) -> None:
            raise AssertionError(f"{name} was called for a descriptor alias")

        return _raise

    monkeypatch.setattr(io_utils, "_create_temp", _forbidden("_create_temp"))
    monkeypatch.setattr(io_utils.os, "replace", _forbidden("os.replace"))
    # Shadows the builtin inside the module only: the path must not be opened by name.
    monkeypatch.setattr(io_utils, "open", _forbidden("open"), raising=False)
    monkeypatch.setattr(Path, "mkdir", _forbidden("Path.mkdir"))
    WRITERS[writer](Path(f"/dev/fd/{fd}"))
    assert path.read_bytes() == b"first\n" + PAYLOAD


def _closed_fd() -> int:
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    os.close(write_fd)
    return write_fd


@pytest.mark.parametrize("call", ["check_writable", *WRITERS])
def test_a_descriptor_that_is_not_open_is_refused_by_name(call: str) -> None:
    alias = Path(f"/dev/fd/{_closed_fd()}")
    fn = check_writable if call == "check_writable" else WRITERS[call]
    with pytest.raises(OSError, match="is not open") as excinfo:
        fn(alias)
    assert excinfo.value.errno == errno.EBADF
    assert excinfo.value.filename == str(alias)


@pytest.mark.parametrize("call", ["check_writable", *WRITERS])
def test_a_read_only_descriptor_is_refused_by_the_preflight_and_the_writers_alike(
    tmp_path: Path, call: str
) -> None:
    path = tmp_path / "input.txt"
    path.write_bytes(b"old\n")
    fd = os.open(path, os.O_RDONLY)
    try:
        alias = Path(f"/dev/fd/{fd}")
        fn = check_writable if call == "check_writable" else WRITERS[call]
        with pytest.raises(OSError, match="not open for writing") as excinfo:
            fn(alias)
        assert excinfo.value.errno == errno.EBADF
        assert excinfo.value.filename == str(alias)
    finally:
        os.close(fd)
    assert path.read_bytes() == b"old\n"
    assert _names(tmp_path) == ["input.txt"]


def test_many_refuses_a_closed_descriptor_before_replacing_the_other_file(tmp_path: Path) -> None:
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"old")
    alias = Path(f"/dev/fd/{_closed_fd()}")
    with pytest.raises(OSError, match="is not open"):
        atomic_write_bytes_many([(chart, b"new"), (alias, b"never")])
    assert chart.read_bytes() == b"old"
    assert _names(tmp_path) == ["chart.png"]


# --- which paths count as an alias -------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/dev/stdin", 0),
        ("/dev/stdout", 1),
        ("/dev/stderr", 2),
        ("/dev/fd/7", 7),
        ("/dev/fd/../fd/7", 7),
        ("/dev/null", None),
        ("/dev/fd", None),
        ("/dev/fd/x", None),
        ("/dev/stdout/x", None),
        ("/dev/stdout.json", None),
        ("/proc/self/fd", None),
    ],
)
def test_the_alias_is_read_off_the_name_alone(path: str, expected: int | None) -> None:
    # Decided on the path as given: nothing here is opened or resolved, and
    # descriptor 7 need not be open.
    assert io_utils._descriptor_fd(Path(path)) == expected


@pytest.mark.parametrize(
    "path",
    [
        "/proc/self/fd/7",
        "/proc/thread-self/fd/7",
        f"/proc/{os.getpid()}/fd/7",
        f"/proc/{os.getpid()}/task/{os.getpid()}/fd/7",
    ],
)
def test_a_proc_alias_counts_only_where_proc_has_that_directory(path: str) -> None:
    # 7 on Linux. On macOS, which has no `/proc`, the path is not an alias
    # (#286): it used to be written to the descriptor although no such file
    # exists there.
    expected = 7 if os.path.isdir(os.path.dirname(path)) else None
    assert io_utils._descriptor_fd(Path(path)) == expected


def test_another_processes_descriptor_is_not_an_alias() -> None:
    other = os.getpid() + 1
    assert io_utils._descriptor_fd(Path(f"/proc/{other}/fd/1")) is None


def test_an_ordinary_path_and_a_symlink_to_one_are_not_aliases(tmp_path: Path) -> None:
    real = tmp_path / "stdout"
    real.write_bytes(b"old\n")
    link = tmp_path / "link"
    link.symlink_to(real)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    for path in (real, link, loop, tmp_path / "missing", tmp_path / "fd" / "1"):
        assert io_utils._descriptor_fd(path) is None


def test_a_chain_of_symlinks_ending_at_an_alias_is_an_alias(tmp_path: Path) -> None:
    inner = tmp_path / "inner"
    inner.symlink_to("/dev/fd/7")
    outer = tmp_path / "outer"
    outer.symlink_to("inner")  # relative: resolved against its own directory
    assert io_utils._descriptor_fd(outer) == 7


# --- a unix socket -----------------------------------------------------------

needs_unix_sockets = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no unix sockets")


@pytest.fixture
def sock() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="s282", dir="/tmp") as d:
        path = Path(d) / "sock"
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(path))
            yield path


@needs_unix_sockets
def test_check_writable_refuses_a_socket(sock: Path) -> None:
    with pytest.raises(OSError, match="socket") as excinfo:
        _within(lambda: check_writable(sock))
    assert excinfo.value.errno == errno.EOPNOTSUPP
    assert excinfo.value.filename == str(sock)
    assert stat.S_ISSOCK(os.lstat(sock).st_mode)
    assert _names(sock.parent) == ["sock"]


@needs_unix_sockets
@pytest.mark.parametrize("writer", list(WRITERS))
def test_every_writer_refuses_a_socket_with_the_error_the_preflight_raises(
    sock: Path, writer: str
) -> None:
    with pytest.raises(OSError, match="socket") as preflight:
        _within(lambda: check_writable(sock))
    with pytest.raises(OSError, match="socket") as written:
        _within(lambda: WRITERS[writer](sock))
    assert (written.value.errno, written.value.strerror, written.value.filename) == (
        preflight.value.errno,
        preflight.value.strerror,
        preflight.value.filename,
    )
    assert type(written.value) is type(preflight.value)
    assert stat.S_ISSOCK(os.lstat(sock).st_mode)
    assert _names(sock.parent) == ["sock"]


@needs_unix_sockets
def test_a_symlink_to_a_socket_is_refused_and_names_the_socket(sock: Path) -> None:
    link = sock.parent / "out.json"
    link.symlink_to(sock)
    for fn in (check_writable, WRITERS["atomic_write_text"]):
        with pytest.raises(OSError, match="socket") as excinfo:
            _within(lambda fn=fn: fn(link))  # type: ignore[misc]
        assert excinfo.value.errno == errno.EOPNOTSUPP
        assert Path(excinfo.value.filename).samefile(sock)
    assert link.is_symlink()
    assert _names(sock.parent) == ["out.json", "sock"]


@needs_unix_sockets
def test_many_refuses_a_socket_before_replacing_the_other_file(sock: Path) -> None:
    # The open of the socket used to come in the rename phase, after the first
    # chart had already been replaced.
    chart = sock.parent / "chart.png"
    chart.write_bytes(b"old")
    with pytest.raises(OSError, match="socket"):
        _within(lambda: atomic_write_bytes_many([(chart, b"new"), (sock, b"never")]))
    assert chart.read_bytes() == b"old"
    assert _names(sock.parent) == ["chart.png", "sock"]


# --- the CLI -----------------------------------------------------------------

CLI = "import sys\nfrom emb_shootout.cli import main\nsys.exit(main(sys.argv[1:]))\n"


def _cli(args: list[str], *, cwd: Path, stdout: object) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603 - our own interpreter and CLI
        [sys.executable, "-c", CLI, *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=stdout,  # type: ignore[arg-type]
        stderr=subprocess.PIPE,
        timeout=TIMEOUT,
        check=False,
    )


@pytest.mark.parametrize("how", ["redirected", "appended", "piped"])
def test_corpus_validate_out_dev_stdout_reports_the_same_line_each_way(
    tmp_path: Path, how: str
) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"chunk_id": "c1", "text": "hello"}) + "\n", encoding="utf-8")
    args = ["corpus", "validate", str(corpus), "--out", "/dev/stdout"]
    report = f"ok: {corpus} rows=1 valid=1 findings=0\n".encode()
    out = tmp_path / "o.txt"
    if how == "piped":
        done = _cli(args, cwd=tmp_path, stdout=subprocess.PIPE)
        got, kept = done.stdout, b""
    else:
        kept = b"first\n" if how == "appended" else b""
        out.write_bytes(kept)
        with out.open("ab" if how == "appended" else "wb") as fh:
            done = _cli(args, cwd=tmp_path, stdout=fh)
        got = out.read_bytes()
    assert done.returncode == 0, done.stderr.decode()
    assert b"failed to write" not in done.stderr
    assert got == kept + report


@needs_unix_sockets
def test_sweep_run_out_socket_is_refused_with_nothing_embedded(
    sock: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    SENT.clear()
    monkeypatch.setitem(providers.PROVIDER_REGISTRY, "hash", _CountingHash)
    codes: list[int] = []
    _within(lambda: codes.append(_sweep(tmp_path, sock)))
    assert codes == [2]
    assert SENT == []  # refused by the pre-flight, before the provider was called
    assert f"failed to write {sock}" in capsys.readouterr().err
    assert stat.S_ISSOCK(os.lstat(sock).st_mode)


# --- controls: green before and after ----------------------------------------


@pytest.mark.parametrize("writer", list(WRITERS))
def test_control_a_regular_file_is_still_replaced_by_a_rename(tmp_path: Path, writer: str) -> None:
    path = tmp_path / "r.json"
    path.write_bytes(b"old\n")
    before = os.stat(path).st_ino
    with path.open("rb"):  # keeps the old inode alive, so its number is not reused
        check_writable(path)
        WRITERS[writer](path)
        assert os.stat(path).st_ino != before
    assert path.read_bytes() == PAYLOAD
    assert _names(tmp_path) == ["r.json"]


def test_control_dev_null_still_passes_the_preflight_and_the_writers() -> None:
    check_writable("/dev/null")
    for write in WRITERS.values():
        write(Path("/dev/null"))


def test_control_a_file_named_like_an_alias_elsewhere_is_an_ordinary_file(tmp_path: Path) -> None:
    path = tmp_path / "dev" / "fd" / "1"
    check_writable(path)
    atomic_write_text(path, "new\n")
    assert path.read_bytes() == PAYLOAD
    assert _names(path.parent) == ["1"]
