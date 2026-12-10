"""Which names count as a descriptor alias, and a number no descriptor can have (#286).

Follow-up to #282/#284, measured on main (16806f5, macOS, Python 3.12.12).
`_descriptor_fd` matched the number with `\\d+` on a `str` and converted it
with a bare `int()`:

1. `--out /dev/fd/99999999999999999999` was `OverflowError: Python int too
   large to convert to C int` from `fcntl`, a traceback at exit 1. A number
   of more than 4300 digits fails earlier, in `int()` itself, with
   `ValueError`. Both are now the `EBADF` a closed descriptor gets, exit 2.
2. `--out '/dev/fd/١'` (ARABIC-INDIC DIGIT ONE, a name that does not exist)
   wrote the report to stdout at exit 0, as did `/proc/self/fd/1` on macOS,
   which has no `/proc`. Neither is an alias now; each fails as the ordinary
   missing path it is.

A leading zero is asked of the filesystem: macOS has `/dev/fd/01` (it is
descriptor 1 there) and Linux does not, so the expected value for that one
spelling is read from the platform.

The `test_control_*` tests pass against the unfixed code.
"""

from __future__ import annotations

import errno
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from emb_shootout import io_utils
from emb_shootout.cli import main
from emb_shootout.io_utils import (
    atomic_write_bytes,
    atomic_write_bytes_many,
    atomic_write_text,
    check_writable,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not os.path.exists("/dev/fd"),
    reason="needs POSIX descriptor aliases under /dev",
)

ARABIC_ONE = chr(0x0661)  # ARABIC-INDIC DIGIT ONE: `str.isdigit`, `\d`, and `int()` all take it
FULLWIDTH_ONE = chr(0xFF11)

# Past C-int range by one, by a lot, and past `int()`'s 4300-digit limit.
OUT_OF_RANGE = {
    "2**31": str(2**31),
    "20 digits": "9" * 20,
    "4301 digits": "9" * 4301,
}

CALLS: dict[str, Callable[[Path], None]] = {
    "check_writable": check_writable,
    "atomic_write_text": lambda p: atomic_write_text(p, "new\n"),
    "atomic_write_bytes": lambda p: atomic_write_bytes(p, b"new\n"),
    "atomic_write_bytes_many": lambda p: atomic_write_bytes_many([(p, b"new\n")]),
}


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"chunk_id": f"c{i:03d}", "text": f"document number {i} discusses topic {i % 3}"}
        for i in range(20)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _results_dir(tmp_path: Path) -> Path:
    """A results directory holding one real result from the hash provider."""
    results = tmp_path / "results"
    results.mkdir()
    out = results / "hash.json"
    args = ["sweep", "run", "--provider", "hash", "--queries", "5"]
    assert main([*args, "--corpus", str(_corpus(tmp_path)), "--out", str(out)]) == 0
    return results


def _closed_fd() -> int:
    fd = os.dup(0)
    os.close(fd)
    return fd


# --- a number no descriptor can have -----------------------------------------


@pytest.mark.parametrize("digits", list(OUT_OF_RANGE.values()), ids=list(OUT_OF_RANGE))
def test_an_out_of_range_number_is_still_an_alias_and_never_converted_whole(digits: str) -> None:
    assert io_utils._descriptor_fd(Path(f"/dev/fd/{digits}")) == io_utils._MAX_FD + 1


@pytest.mark.parametrize("digits", list(OUT_OF_RANGE.values()), ids=list(OUT_OF_RANGE))
@pytest.mark.parametrize("call", list(CALLS))
def test_an_out_of_range_number_is_ebadf_naming_the_path(call: str, digits: str) -> None:
    path = Path(f"/dev/fd/{digits}")
    with pytest.raises(OSError, match="Bad file descriptor") as excinfo:
        CALLS[call](path)
    assert excinfo.value.errno == errno.EBADF
    assert excinfo.value.filename == str(path)


def test_check_descriptor_refuses_past_the_largest_c_int() -> None:
    with pytest.raises(OSError, match="out of range") as excinfo:
        io_utils._check_descriptor(Path("/dev/fd/x"), io_utils._MAX_FD + 1)
    assert excinfo.value.errno == errno.EBADF


@pytest.mark.parametrize("digits", ["9" * 20, "9" * 4301], ids=["20 digits", "4301 digits"])
@pytest.mark.parametrize("command", ["corpus validate", "sweep run", "sweep aggregate", "plot"])
def test_the_cli_exits_2_for_an_out_of_range_descriptor(
    command: str, digits: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    out = f"/dev/fd/{digits}"
    if command == "corpus validate":
        argv = ["corpus", "validate", str(_corpus(tmp_path)), "--out", out]
    elif command == "sweep run":
        argv = ["sweep", "run", "--provider", "hash", "--queries", "5"]
        argv += ["--corpus", str(_corpus(tmp_path)), "--out", out]
    elif command == "sweep aggregate":
        argv = ["sweep", "aggregate", "--results-dir", str(_results_dir(tmp_path)), "--out", out]
    else:
        argv = ["sweep", "plot", "--results-dir", str(_results_dir(tmp_path)), "--out-png", out]
    capfd.readouterr()
    code = main(argv)
    captured = capfd.readouterr()
    assert code == 2
    assert "failed to write" in captured.err
    assert "Bad file descriptor" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_sweep_aggregate_reports_a_name_too_long_to_stat_as_a_write_failure(
    fmt: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # What the 4301-digit case above ran into after the descriptor check: the
    # read of the destination for its table markers stat-ed the name outside
    # its `try`, and `ENAMETOOLONG` escaped as a traceback. An ordinary long
    # name did the same.
    out = tmp_path / ("a" * 4301)
    argv = ["sweep", "aggregate", "--results-dir", str(_results_dir(tmp_path))]
    capfd.readouterr()
    code = main([*argv, "--format", fmt, "--out", str(out)])
    captured = capfd.readouterr()
    assert code == 2
    assert "failed to write" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


# --- names that are not an alias ---------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        f"/dev/fd/{ARABIC_ONE}",
        f"/dev/fd/{FULLWIDTH_ONE}",
        f"/dev/fd/1{ARABIC_ONE}",
        f"/proc/self/fd/{ARABIC_ONE}",
        f"/proc/thread-self/fd/{FULLWIDTH_ONE}",
    ],
)
def test_a_non_ascii_digit_is_not_a_descriptor_number(path: str) -> None:
    assert io_utils._descriptor_fd(Path(path)) is None


@pytest.mark.parametrize("call", list(CALLS))
def test_a_non_ascii_digit_name_fails_as_a_path_and_reaches_no_descriptor(
    call: str, capfd: pytest.CaptureFixture[str]
) -> None:
    path = Path(f"/dev/fd/{ARABIC_ONE}")
    assert not os.path.lexists(path)
    with pytest.raises(OSError):  # noqa: PT011 - the errno is the platform's, for a missing path
        CALLS[call](path)
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_the_cli_does_not_write_a_non_ascii_digit_name_to_stdout(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    out = f"/dev/fd/{ARABIC_ONE}"
    code = main(["corpus", "validate", str(_corpus(tmp_path)), "--out", out])
    captured = capfd.readouterr()
    assert code == 2
    assert f"failed to write {out}" in captured.err
    assert captured.out == ""


def test_a_proc_alias_is_not_one_where_the_directory_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What macOS answers for real; forced here so Linux CI holds it too.
    real_isdir = os.path.isdir
    monkeypatch.setattr(
        io_utils.os.path, "isdir", lambda p: False if str(p).startswith("/proc") else real_isdir(p)
    )
    assert io_utils._descriptor_fd(Path("/proc/self/fd/1")) is None
    assert io_utils._descriptor_fd(Path(f"/proc/{os.getpid()}/fd/1")) is None
    assert io_utils._descriptor_fd(Path("/dev/fd/1")) == 1


def test_a_leading_zero_on_a_closed_descriptor_is_not_an_alias() -> None:
    fd = _closed_fd()
    path = Path(f"/dev/fd/0{fd}")
    assert not os.path.lexists(path)
    assert io_utils._descriptor_fd(path) is None
    assert io_utils._descriptor_fd(Path(f"/dev/fd/000{fd}")) is None


def test_a_leading_zero_is_an_alias_exactly_where_the_platform_has_the_name() -> None:
    # macOS has `/dev/fd/01`; Linux does not. Green against the unfixed code
    # on macOS, where the name exists and both versions answer 1.
    expected = 1 if os.path.lexists("/dev/fd/01") else None
    assert io_utils._descriptor_fd(Path("/dev/fd/01")) == expected


def test_a_leading_zero_does_not_hide_an_out_of_range_number() -> None:
    # Such a name never exists, so it is an ordinary path; the point is that
    # deciding so converts nothing and raises nothing.
    assert io_utils._descriptor_fd(Path("/dev/fd/0" + "9" * 4301)) is None


# --- controls: green against the unfixed code --------------------------------


def test_control_a_closed_descriptor_is_still_ebadf_with_its_number() -> None:
    fd = _closed_fd()
    with pytest.raises(OSError, match=f"descriptor {fd} is not open") as excinfo:
        check_writable(Path(f"/dev/fd/{fd}"))
    assert excinfo.value.errno == errno.EBADF


def test_control_the_largest_c_int_is_an_ordinary_closed_descriptor() -> None:
    # Spelled out, not read from `io_utils._MAX_FD`, so this runs against the
    # unfixed code too.
    largest = 2**31 - 1
    assert io_utils._descriptor_fd(Path(f"/dev/fd/{largest}")) == largest
    with pytest.raises(OSError, match="is not open") as excinfo:
        check_writable(Path(f"/dev/fd/{largest}"))
    assert excinfo.value.errno == errno.EBADF


def test_control_an_open_descriptor_is_still_written_through() -> None:
    read_fd, write_fd = os.pipe()
    try:
        assert io_utils._descriptor_fd(Path(f"/dev/fd/{write_fd}")) == write_fd
        atomic_write_bytes(Path(f"/dev/fd/{write_fd}"), b"new\n")
        os.set_blocking(read_fd, False)
        assert os.read(read_fd, 100) == b"new\n"
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_control_zero_alone_is_descriptor_zero() -> None:
    assert io_utils._descriptor_fd(Path("/dev/fd/0")) == 0
