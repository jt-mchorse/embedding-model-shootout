"""Atomic on-disk write helper.

The shootout writes several artifact kinds whose downstream consumers
cannot tolerate partial files:

- `sweep run --output <P>` writes one per-provider result JSON; D-007
  says the aggregator scans `*.json` and merges. A half-written file
  poisons the aggregator (`json.JSONDecodeError`) or, worse, silently
  truncates the providers that the plot subcommand renders against.
- `sweep aggregate --out docs/benchmarks.md` writes the markdown that
  the README's "Benchmarks" section is rendered from on GitHub. A
  partial render is the front-page failure mode.
- `corpus build --out <P>` writes the JSONL corpus that every sweep
  reads. The corpus is row-oriented so a truncation at a row boundary
  passes the parser silently — quality numbers drift down without a
  loud signal.
- `notebooks/_build_notebook.py` writes `notebooks/embedding_shootout.ipynb`;
  a partial notebook breaks `jupyter nbconvert` and the README link.

`Path.write_text` and the `open("w") + f.write(...)` shape are both
non-atomic: SIGINT/SIGTERM/disk-full/OOM between the implicit truncate
and `close()` flush leaves the destination zero-length or partial.

`atomic_write_text` (and `atomic_write_bytes`, for the charts
`sweep plot` writes to the committed `docs/pareto.png`/`.svg`, #245)
writes to a sibling temp file in the same directory, `fsync`s, then
`os.replace`s. Same-directory placement is load-bearing: guarantees same filesystem so the POSIX rename cannot
fall back to a copy.

This module is the package-level home for the helper, per D-009 in
this repo (matches D-015 in `llm-eval-harness` and the portfolio
standard `rag_kit/io_utils.atomic_write_text` from
`rag-production-kit#44/#45`).
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

try:  # POSIX only; a descriptor alias is never recognised where it is missing.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

# Cap the target basename's contribution to the temp filename. The temp name is
# `.<base>.<random>.tmp`; the affixes add ~13-20 bytes, so prepending a full
# basename that is itself near NAME_MAX (255 on ext4/APFS) overflows the limit
# and the write fails with `OSError: [Errno 63] File name too long` — even though
# a plain `Path.write_text` of that same target succeeds (sibling of
# rag-production-kit#128 and mcp-server-cookbook#96). The base in the temp name
# is cosmetic (`ls`-ability); uniqueness comes from `_create_temp`'s random
# component, so truncating it is safe. Budget is in BYTES (NAME_MAX is a byte
# limit) and we trim on a char boundary so multibyte names are never split
# mid-codepoint.
_MAX_TEMP_BASE_BYTES = 200


def _name_bytes(base: str) -> int:
    """Length of *base* in the bytes the filesystem actually sees.

    `os.fsencode`, not `base.encode("utf-8")` (#135). Both halves of the
    comment above are true and the old implementation still counted the wrong
    bytes: NAME_MAX limits the bytes handed to the kernel, which is
    `os.fsencode` — `sys.getfilesystemencoding()` together with
    `sys.getfilesystemencodeerrors()`, i.e. `surrogateescape` on POSIX.

    That handler is why the distinction bites rather than being pedantry. A
    path byte that is not valid UTF-8 arrives in Python as a lone surrogate in
    `U+DC80..U+DCFF`, and strict `str.encode("utf-8")` refuses to encode it —
    so `_cap_base_for_temp` used to raise `UnicodeEncodeError` on a destination
    the OS can name, *before* reaching the length question. `sys.argv` decodes
    with the same handler, so a shell `--out $'report\\xff.json'` is
    enough.

    `UnicodeEncodeError` is a `ValueError`, so none of the three write-seam
    guards catches it. `_cmd_sweep_run`'s says it is "the one write seam
    #75/#87 never reached; the sibling seams ... already honor the exit-2
    write-failure contract" — true, and counted in *seams*. The population is
    ways an operator-supplied `--out` can fail to be written, and an
    unencodable name is a member of it that is not an `OSError`, so all three
    guards let it through together. For `corpus validate` that is not just
    noise: the command ends `return 0 if report.ok else 1`, so the leaked
    exit 1 is the documented "the corpus has findings".

    `os.fsencode` never raises: `surrogateescape` on POSIX, `surrogatepass` on
    Windows, so every `str` a `Path` can hold round-trips. For a name that is
    valid UTF-8 it returns exactly the old number, so the budget is unchanged
    for every name that worked before.
    """
    return len(os.fsencode(base))


def _cap_base_for_temp(base: str) -> str:
    if _name_bytes(base) <= _MAX_TEMP_BASE_BYTES:
        return base
    out = base
    while out and _name_bytes(out) > _MAX_TEMP_BASE_BYTES:
        out = out[:-1]
    return out


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write *text* to *path* atomically.

    On success the destination contains exactly *text*. On any failure
    path (signal, disk-full, OOM during flush), the destination is
    either unchanged (overwrite case) or absent (new-file case) —
    never partial.

    Parent directories are created with `mkdir(parents=True,
    exist_ok=True)` so callers don't have to gate on the parent
    themselves.

    A symlinked destination is written THROUGH, as `Path.write_text` does
    (#195): see `_resolve_symlinked_target`.

    By kind of existing target: a regular file is replaced by the rename; a
    read-only one is refused (#277); a directory is refused; a socket is
    refused (#282); a device or a FIFO (`/dev/null`) is written straight
    through with no temp file and no rename (#279), see
    `_is_passthrough_target`.

    A name for one of this process's open descriptors (`/dev/stdout`,
    `/dev/fd/3`) is written through that descriptor whatever it is open on
    (#282), see `_descriptor_fd`.
    """
    _atomic_write(Path(path), text, "w", encoding)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """`atomic_write_text` for bytes: the same never-partial write (#245).

    `sweep plot` called `fig.savefig(path)` straight onto the committed
    `docs/pareto.png`/`.svg`, so a write that failed partway (ENOSPC, EFBIG)
    left a truncated chart where the previous one had been -- measured 58336
    bytes -> 4096 with the file size capped at 4 KB. The chart is rendered into
    memory and handed here instead. One implementation with the text writer, so
    the symlink write-through (#195), the mode copy (#165), the temp-file
    cleanup, the device/FIFO write-through (#279) and the descriptor-alias and
    socket rules (#282) cannot drift between the two.
    """
    _atomic_write(Path(path), data, "wb", None)


def atomic_write_bytes_many(items: Sequence[tuple[str | Path, bytes]]) -> None:
    """`atomic_write_bytes` for several files that must change together (#251).

    `sweep plot --out-png X --out-svg Y` wrote the two charts one after the
    other, each atomically, so a disk-full on the SVG came after the PNG had
    been replaced: the command exited 2 with the two charts plotting different
    results (measured on a 2 MB HFS+ image filled to 28 KB free). Every file
    is staged first -- written, fsynced and given its target's mode in a temp
    file beside the target -- and the renames start only once all of them are
    staged, so a failure while staging (ENOSPC, EFBIG, an unwritable parent)
    leaves every target as it was and no temp file behind.

    The renames themselves are not one atomic step across files; what makes
    the second one fail after the first succeeded (an immutable target, a
    sticky directory) is what `check_writable` refuses up front, and
    `render_pareto` preflights every chart with it.

    An `OSError` with no filename -- a disk-full on `write`/`fsync` names
    nothing -- is re-raised with the path the caller passed, so the error says
    which of the files could not be written.

    A target that is a device or a FIFO has nothing to stage (#279, see
    `_is_passthrough_target`). It is written straight through in the rename
    phase, in the caller's order, so a staging failure on another file still
    leaves it unwritten.
    """
    # (as passed, target, temp); temp is None for a write-through target.
    staged: list[tuple[Path, Path, Path | None, bytes]] = []
    try:
        for path, data in items:
            try:
                target, tmp_path = _stage(Path(path), data, "wb", None)
            except OSError as e:
                raise _naming(e, path) from e
            staged.append((Path(path), target, tmp_path, data))
        while staged:
            path, target, tmp_path, data = staged[0]
            try:
                if tmp_path is None:
                    _write_through(target, data, "wb", None)
                else:
                    os.replace(tmp_path, target)
            except OSError as e:
                raise _naming(e, path) from e
            staged.pop(0)
    finally:
        for _path, _target, tmp_path, _data in staged:
            if tmp_path is not None:
                with contextlib.suppress(FileNotFoundError):
                    tmp_path.unlink()


def _naming(e: OSError, path: str | Path) -> OSError:
    """*e*, or the same error with *path* as its filename if it names no file (#251)."""
    if e.filename is not None or e.errno is None:
        return e
    return type(e)(e.errno, e.strerror, os.fspath(path))


def _atomic_write(path: Path, payload: str | bytes, mode: str, encoding: str | None) -> None:
    target, tmp_path = _stage(path, payload, mode, encoding)
    if tmp_path is None:
        _write_through(target, payload, mode, encoding)
        return
    try:
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()
        raise


def _stage(
    path: Path, payload: str | bytes, mode: str, encoding: str | None
) -> tuple[Path, Path | None]:
    """Write *payload* to a temp file beside *path*'s target; return `(target, temp)`.

    Everything `_atomic_write` does short of the rename, split out so
    `atomic_write_bytes_many` can stage several files before renaming any
    (#251). On failure the temp file is removed and nothing is returned.

    For a device or a FIFO nothing is staged and `temp` is `None` (#279): the
    caller writes it with `_write_through` where it would have renamed.
    """
    # A name for an open descriptor is decided on the path AS GIVEN, before
    # anything resolves or stats it (#282). Checked here, while staging, so
    # `atomic_write_bytes_many` refuses a closed descriptor before any rename.
    fd = _descriptor_fd(path)
    if fd is not None:
        _check_descriptor(path, fd)
        return path, None
    target = _resolve_symlinked_target(path)
    _refuse_socket(target)
    if _is_passthrough_target(target):
        return target, None
    # A read-only existing target is refused, as `Path.write_text` refuses it,
    # instead of being renamed over (#277). See `_refuse_unwritable_target`.
    _refuse_unwritable_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = _create_temp(target)
    try:
        # `os.fdopen` owns *fd* from here: if it raises (unknown codec), `io.open`
        # has already closed it, and the `except` below removes the temp file.
        with os.fdopen(fd, mode, encoding=encoding) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        _copy_existing_mode(target, tmp_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()
        raise
    return target, tmp_path


def _is_passthrough_target(target: Path) -> bool:
    """True if *target* exists and is neither a regular file nor a directory (#279).

    A character device (`/dev/null`) or a FIFO; a socket is refused by
    `_refuse_socket` before this is asked (#282). Temp-file-plus-rename
    is wrong for all of them: `--out /dev/null` failed with `EPERM` on a temp
    file in `/dev` the operator never named, and a FIFO was renamed over, so
    it became a regular file and the process reading the pipe waited forever
    (measured on bbdb943). `Path.write_text`, the call this helper replaced,
    opens such a target and writes into it; atomicity has no meaning for a
    device or a pipe. The symlink fix (#195) and the read-only fix (#277) each
    restored `write_text` behaviour for one kind of existing target, and this
    is the kind neither covered.

    Called on the RESOLVED target, so a symlink to `/dev/null` counts. A
    missing target is the create case and a link loop raises its `ELOOP`
    later, as before, so both are `False` here. Regular files and directories
    keep every existing refusal. The sibling repos' helpers apply the same
    rule.
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return False
    return not stat.S_ISREG(st_mode) and not stat.S_ISDIR(st_mode)


def _write_through(target: Path, payload: str | bytes, mode: str, encoding: str | None) -> None:
    """Write *payload* into the existing device or FIFO *target* (#279).

    The same `mode`/`encoding` (and default newline handling) the temp file is
    opened with. No temp file, rename, fsync or chmod; whatever `OSError` the
    open or the write raises propagates to the caller's write seam.

    A descriptor alias (#282) is written through a DUPLICATE of the descriptor
    and never re-opened by name. Re-opening is where the platforms differ: on
    Linux `open("/dev/stdout", "w")` is a fresh open of whatever file stdout
    is on, with `O_TRUNC` and its own offset 0, so under `>> log` it would
    empty the log; on macOS the same call behaves like `dup`. A duplicate
    shares the shell's offset and append flag on both, so the bytes land
    where a `print` would have put them. Python's own buffered stream for
    that descriptor is flushed first, to keep what was printed before in
    front of what is written now.
    """
    fd = _descriptor_fd(target)
    if fd is None:
        with open(target, mode, encoding=encoding) as out:
            out.write(payload)
        return
    _check_descriptor(target, fd)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            if stream is not None and stream.fileno() == fd:
                stream.flush()
    try:
        dup_fd = os.dup(fd)
    except OSError as e:
        raise _naming(e, target) from e
    # `os.fdopen` owns *dup_fd* from here, as in `_stage`. Mode "w" on an
    # existing descriptor opens nothing, so nothing is truncated.
    try:
        with os.fdopen(dup_fd, mode, encoding=encoding) as out:
            out.write(payload)
    except OSError as e:
        raise _naming(e, target) from e


# `/dev/stdout`-style names for an open descriptor (#282). `/dev/fd/N` on every
# POSIX system; `/proc/self/fd/N` and `/proc/<pid>/fd/N` (also under
# `task/<tid>`) on Linux, where `/dev/fd` and `/dev/std*` are symlinks to them.
#
# ASCII digits only (#286): `\d` on a `str` also matches every other Unicode
# decimal digit, and `int()` converts them, so `/dev/fd/<ARABIC-INDIC ONE>`, a
# name no platform has, was written to descriptor 1.
_DESCRIPTOR_ALIAS = re.compile(
    r"/dev/(?:fd/(?P<dev>[0-9]+)|(?P<std>stdin|stdout|stderr))"
    r"|/proc/(?P<proc>self|thread-self|[0-9]+)(?:/task/[0-9]+)?/fd/(?P<procfd>[0-9]+)"
)
_STD_FDS = {"stdin": 0, "stdout": 1, "stderr": 2}
_MAX_LINK_HOPS = 40
# A descriptor is a C `int`. A number past this is no descriptor, and
# `fcntl.fcntl` raises `OverflowError` for it instead of `EBADF` (#286).
_MAX_FD = 2**31 - 1


def _alias_number(name: str, digits: str) -> int | None:
    """The descriptor *digits* names in the alias path *name*, or `None` if it names none (#286).

    Three things a bare `int(digits)` got wrong, measured on 16806f5:

    - A number outside C-int range (`/dev/fd/99999999999999999999`) reached
      `fcntl` and raised `OverflowError`, and one of more than 4300 digits
      raised `ValueError` from `int()` itself; both were tracebacks at exit 1.
      Either comes back as `_MAX_FD + 1`, which `_check_descriptor` refuses
      with the `EBADF` it gives a closed descriptor. The digits are never
      converted unless they are few enough to be in range.
    - `/proc/self/fd/1` was written to stdout on macOS, which has no `/proc`.
      An alias counts only where the directory it would live in exists.
    - A leading zero (`/dev/fd/01`) is a name macOS has and Linux does not, so
      that spelling is asked of the filesystem: it counts only if it exists.
      `/dev/fd/09` with descriptor 9 closed is then an ordinary missing path.
    """
    if not os.path.isdir(os.path.dirname(name)):
        return None
    significant = digits.lstrip("0") or "0"
    if significant != digits and not os.path.lexists(name):
        return None
    if len(significant) > len(str(_MAX_FD)):
        return _MAX_FD + 1
    return min(int(significant), _MAX_FD + 1)


def _descriptor_fd(path: Path) -> int | None:
    """The descriptor number if *path* names one of THIS process's descriptors (#282).

    `--out /dev/stdout` worked when stdout was a pipe or a terminal and failed
    when it was redirected to a file. `os.stat("/dev/stdout")` reports whatever
    the descriptor is open on, so a redirected stdout looked like a regular
    file and went down the temp-file-plus-rename path: on macOS the temp file
    was attempted inside `/dev/fd` (`ENOENT`, measured on 36cd2c2); on Linux
    `/dev/stdout` is a symlink through `/proc/self/fd/1` to the real file, so
    the path resolves to that file, and renaming a new file over it leaves the
    shell's descriptor on the old inode, while a pipe resolves to a
    `pipe:[N]` name that does not exist.

    So the question is asked of the NAME, before anything stats or resolves
    it, and the answer cannot depend on what the descriptor is open on or on
    how the platform spells the alias. A spelling the platform does not have
    at all is not an alias (#286), see `_alias_number`. The path as given is matched first;
    then each symlink hop of its final component, so `out.json -> /dev/stdout`
    and macOS's own `/dev/stdout -> fd/1` are both found. A hop is read with
    `os.readlink`, one at a time: `realpath` would run straight through the
    alias to what it points at.

    `/proc/<pid>/fd/N` counts only for this process's pid. Another process's
    descriptor cannot be duplicated, so such a path is left to the rules for
    ordinary paths, as before.
    """
    current = os.path.abspath(path)
    for _ in range(_MAX_LINK_HOPS):
        match = _DESCRIPTOR_ALIAS.fullmatch(current)
        if match is not None:
            if match["std"] is not None:
                return _STD_FDS[match["std"]]
            if match["dev"] is not None:
                return _alias_number(current, match["dev"])
            if match["proc"] in ("self", "thread-self", str(os.getpid())):
                return _alias_number(current, match["procfd"])
            return None
        try:
            link = os.readlink(current)
        except (OSError, ValueError):
            return None  # not a symlink (or missing): an ordinary path
        current = os.path.normpath(os.path.join(os.path.dirname(current), link))
    return None


def names_stdout(path: str | Path) -> bool:
    """True if a write to *path* lands in the stream this process's stdout is open on (#289).

    For the CLI's status lines. #282 made `--out /dev/stdout` a destination,
    and four commands then printed their one-line summary to stdout after the
    artifact, so a consumer of the stream got the artifact plus a line that is
    not part of it: `corpus validate` rejected the corpus `corpus build` had
    just written there, and the JSON no longer parsed.

    The question is asked of the name with `_descriptor_fd`, the rule the
    writers use, so the two cannot disagree about what is an alias: a path
    this returns True for is one the writer sends through the descriptor.
    Descriptor 1 by any spelling (`/dev/stdout`, `/dev/fd/1`, a symlink to
    either) is stdout. Another descriptor counts when it is open on the same
    file or pipe as descriptor 1 (`--out /dev/fd/3 3>&1`), compared by
    `fstat` identity, because the bytes then reach the same reader. An
    ordinary path is never stdout here, whatever stdout is redirected to: the
    writer replaces an ordinary file by rename.
    """
    fd = _descriptor_fd(Path(path))
    if fd is None:
        return False
    if fd == 1:
        return True
    try:
        return os.path.samestat(os.fstat(fd), os.fstat(1))
    except (OSError, OverflowError, ValueError):
        return False  # not open, or no descriptor at all: the write reports it


class _DiscardingStream(io.TextIOBase):
    """A text stream that accepts every write and keeps none of it (#293)."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


_STDERR_FD = 2


def _occupy_closed_descriptor_2() -> tuple[int, int] | None:
    """Open the null device on descriptor 2 if descriptor 2 is closed (#293).

    Returns the `(st_dev, st_ino)` of what was opened, or `None` if
    descriptor 2 was already open or the null device could not be put there:
    this is a precaution, not something a command depends on.
    """
    try:
        os.fstat(_STDERR_FD)
    except OSError as e:
        if e.errno != errno.EBADF:
            return None
    else:
        return None
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return None
    try:
        if fd != _STDERR_FD:
            # Descriptor 0 or 1 was closed as well and `os.open` returned
            # that one; `dup2` makes its copy inheritable by default.
            try:
                os.dup2(fd, _STDERR_FD)
            finally:
                os.close(fd)
        else:
            os.set_inheritable(_STDERR_FD, True)  # as an ordinary stderr is
        st = os.fstat(_STDERR_FD)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _release_descriptor_2(occupied: tuple[int, int]) -> None:
    """Close descriptor 2 again if it is still what `_occupy_closed_descriptor_2` opened.

    The command may have pointed descriptor 2 somewhere else in the meantime;
    that descriptor is not this function's to close.
    """
    try:
        st = os.fstat(_STDERR_FD)
    except OSError:
        return
    if (st.st_dev, st.st_ino) == occupied:
        with contextlib.suppress(OSError):
            os.close(_STDERR_FD)


@contextlib.contextmanager
def stderr_or_discard() -> Iterator[None]:
    """Give the block a stderr to write to when the process has none (#293).

    Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup
    (`2>&-`, as some cron wrappers and daemons do). `sys.stderr.write(...)`
    then raises `AttributeError`, so the CLI exited 1 with no message at its
    first diagnostic, and argparse printed its usage line on stdout instead.

    Two things are put in place for as long as the block runs, and both are
    undone when it ends, so a program that calls `cli.main([...])` in process
    finds `sys.stderr` and descriptor 2 as it left them:

    - `sys.stderr`, when it is `None`, is a stream that discards what it is
      given. With no stderr the diagnostics have nowhere to go; the exit code
      and stdout are what `2>/dev/null` produces.
    - Descriptor 2, when it is closed, is opened on the null device. The
      kernel gives a new file the lowest free descriptor, so the writer's
      temp file was opened on descriptor 2 (measured: 2 with stderr closed,
      3 with `2>/dev/null`). Anything that writes to descriptor 2 by number,
      such as a child process or a C library, would then have written into
      the artifact.

    A `sys.stderr` that is a stream is never touched, and neither is a
    descriptor 2 that is open on anything.
    """
    occupied = _occupy_closed_descriptor_2()
    replaced = sys.stderr is None
    if replaced:
        sys.stderr = _DiscardingStream()
    try:
        yield
    finally:
        if replaced:
            sys.stderr = None
        if occupied is not None:
            _release_descriptor_2(occupied)


def _check_descriptor(path: Path, fd: int) -> None:
    """Raise `EBADF`, naming *path*, unless descriptor *fd* is open for writing (#282).

    The writers and `check_writable` both call this, so the pre-flight refuses
    exactly what the write refuses: a descriptor that is not open
    (`/dev/fd/9`), or one open read-only (`/dev/stdin` under `< file`), whose
    `write` would fail with the same `EBADF`. Nothing is opened or written, so
    a pipe with a slow reader does not block here.

    A number no descriptor can have (#286, past `_MAX_FD`) gets the same
    error without being handed to `fcntl`, and without being printed: it can
    be thousands of digits long, and the path in the error already shows it.
    """
    if fd > _MAX_FD:
        raise OSError(
            errno.EBADF,
            "Bad file descriptor (the descriptor number is out of range)",
            str(path),
        )
    if fcntl is None:  # pragma: no cover - no alias is recognised without it
        return
    try:
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    except OSError as e:
        raise OSError(
            errno.EBADF, f"Bad file descriptor (descriptor {fd} is not open)", str(path)
        ) from e
    if flags & os.O_ACCMODE == os.O_RDONLY:
        raise OSError(
            errno.EBADF,
            f"Bad file descriptor (descriptor {fd} is not open for writing)",
            str(path),
        )


def _refuse_socket(target: Path) -> None:
    """Raise `OSError` if *target* is a unix socket (#282).

    A socket cannot be opened as a file: `open` fails with `EOPNOTSUPP` on
    macOS and `ENXIO` on Linux. #280 left that failure to the writer's `open`,
    and `check_writable`, which opens nothing, passed the same path -- so
    `sweep run --out <socket>` embedded the whole sweep and then failed to
    write it, the case the pre-flight exists for. In `atomic_write_bytes_many`
    the open came in the rename phase, after an earlier chart had already been
    replaced. Refusing here, in the pre-flight and in the writers' shared
    staging step, gives one error on every platform before anything is
    written. Called on the RESOLVED target, so a symlink to a socket counts.
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return
    if stat.S_ISSOCK(st_mode):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported on socket", str(target))


def check_writable(path: str | Path) -> None:
    """Raise the `OSError` `atomic_write_text(path, ...)` would, without writing (#200).

    A preflight for a write that comes after paid work: `sweep run --out` was
    touched only once the provider had embedded the whole corpus and every
    query, so an unwritable path billed a full sweep and then discarded it.
    This does what the writer does -- the same symlink resolution (#195), the
    same parent `mkdir`, the same exclusively-created temp file beside the
    target -- and removes the temp file again, so a path passes exactly when
    the real write would get that far. An existing directory is refused too:
    the writer's final `os.replace` onto it would fail. llm-eval-harness#287's
    helper, ported against this module's own writer.

    The same goes for an existing target the rename is refused onto (#251):
    one flagged immutable or append-only (`chflags uchg`; BSD/macOS expose the
    flags in `st_flags`), or one in a sticky directory (`/tmp`) that belongs
    to another user. Both passed and then failed with EPERM at the
    `os.replace`, after `sweep run` had embedded the whole sweep. Linux keeps
    `chattr +i` out of `stat` (it takes an `FS_IOC_GETFLAGS` ioctl), so that
    one is still only found by the write.

    A read-only existing target (`chmod 444`) is refused with the `EACCES` the
    writer now raises for it (#277), see `_refuse_unwritable_target`.

    A device or a FIFO (#279) is written straight through by the writer, with
    no temp file, so the answer for it is the target's own write permission
    and not the parent directory's: `/dev/null` passes although `/dev` is not
    writable. Nothing is opened, so a FIFO with no reader does not block here.

    A unix socket is refused (#282): the writer cannot open one, and this
    passed it. A name for one of this process's descriptors (`/dev/stdout`,
    `/dev/fd/3`) passes when the descriptor is open for writing, which is what
    the writer needs of it, see `_descriptor_fd`.
    """
    path = Path(path)
    fd = _descriptor_fd(path)
    if fd is not None:
        _check_descriptor(path, fd)
        return
    target = _resolve_symlinked_target(path)
    _refuse_socket(target)
    if _is_passthrough_target(target):
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
        return
    if target.is_dir():
        raise IsADirectoryError(21, "Is a directory", str(target))
    try:
        st = os.stat(target)  # what `_copy_existing_mode` stats: a link loop raises here
    except FileNotFoundError:
        st = None
    target.parent.mkdir(parents=True, exist_ok=True)
    if st is not None:
        _refuse_unwritable_target(target)
        _check_replaceable(target, st)
    fd, tmp_path = _create_temp(target)
    os.close(fd)
    tmp_path.unlink()


def _refuse_unwritable_target(target: Path) -> None:
    """Raise `PermissionError` if *target* exists and cannot be written (#277).

    `os.replace` swaps the directory ENTRY, so only the directory's write bit
    is checked and the target's own is never consulted: a `chmod 444` file
    was silently rewritten by all three writers, mode still 0444, while
    `Path.write_text`, the call they replaced, opens the file for writing and
    fails with `EACCES`. Raising the same error here, before the temp file
    exists, keeps that contract and leaves nothing behind; the CLI's
    `except OSError` write seams turn it into `failed to write` + exit 2, as
    their comments already said they did for a "read-only path". In
    `atomic_write_bytes_many` it fires while staging, so no target has been
    renamed yet. `check_writable` runs it too, so the preflight does not
    approve a path the writer then refuses.

    `os.access` asks the kernel the same question the open would, so root
    (which `Path.write_text` lets through) still writes. The `os.stat` first
    keeps a missing target -- the create case -- out of the check, and lets a
    link loop raise its own ELOOP rather than a misleading `EACCES`. Like
    `Path.write_text`, this is a check at open time, not a lock: a `chmod`
    racing the write is not covered. prompt-regression-suite#318's helper.
    """
    try:
        os.stat(target)
    except FileNotFoundError:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))


# The `st_flags` bits that make `rename(2)` onto a file fail with EPERM (#251).
# `getattr`: `stat` has these constants only where `st_flags` exists (BSD/macOS).
_NO_REPLACE_FLAGS = 0
for _name in ("UF_IMMUTABLE", "SF_IMMUTABLE", "UF_APPEND", "SF_APPEND"):
    _NO_REPLACE_FLAGS |= getattr(stat, _name, 0)


def _check_replaceable(target: Path, st: os.stat_result) -> None:
    """Raise the EPERM `os.replace(tmp, target)` would, for an existing *target* (#251)."""
    if getattr(st, "st_flags", 0) & _NO_REPLACE_FLAGS:
        raise PermissionError(
            1, "Operation not permitted (file is immutable or append-only)", str(target)
        )
    # A sticky directory lets only the file's owner, the directory's owner and
    # root replace a file in it (sticky(7)); the temp file's own create is fine.
    euid = os.geteuid() if hasattr(os, "geteuid") else None
    if euid is None or euid == 0 or st.st_uid == euid:
        return
    parent = os.stat(target.parent)
    if parent.st_mode & stat.S_ISVTX and parent.st_uid != euid:
        raise PermissionError(
            1, "Operation not permitted (another user's file in a sticky directory)", str(target)
        )


# File mode (#165, portfolio-ops#81). This helper used to create its temp file
# with `tempfile.NamedTemporaryFile`, which always opens 0600 regardless of the
# umask, and `os.replace` carries the temp file's mode onto the target. So every
# file it wrote was owner-only, and an overwrite of an existing 0644 file
# demoted it to 0600 — neither of which the `Path.write_text` it replaced did.
# The temp file is now opened with mode 0o666 so the KERNEL applies the umask
# (reading the umask via `os.umask(0); os.umask(old)` would briefly set a
# process-wide umask of 0 for every other thread), and an existing target's
# mode is copied onto the temp file before the rename.
_TEMP_ATTEMPTS = 100


def _create_temp(target: Path) -> tuple[int, Path]:
    """Exclusively create `.<capped-base>.<random>.tmp` beside *target*.

    Same name shape and random-component length (8 chars) as the
    `NamedTemporaryFile` it replaces, so `_MAX_TEMP_BASE_BYTES` budgets it
    unchanged. `O_EXCL` gives the same no-clobber guarantee; a collision just
    draws another name.
    """
    prefix = f".{_cap_base_for_temp(target.name)}."
    for _ in range(_TEMP_ATTEMPTS):
        candidate = target.parent / f"{prefix}{secrets.token_hex(4)}.tmp"
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        return fd, candidate
    raise FileExistsError(f"could not create a unique temp file beside {target}")


def _resolve_symlinked_target(target: Path) -> Path:
    """The file a write to *target* lands in: through a symlink, as `write_text` does (#195).

    `os.replace` renames onto the LINK, not the file it points at. So a
    symlinked `--out` became a regular file and the linked file kept its old
    contents, while the `Path.write_text` this helper replaced writes through
    the link. `_copy_existing_mode` already followed the link (`os.stat`), so
    the linked file's mode was copied onto a file that then replaced the link
    instead (sibling of python-async-llm-pipelines#157).

    Resolving here also places the temp file beside the RESOLVED file, which
    keeps the rename on one filesystem when the link points at a different
    one, and hands `_create_temp` the resolved basename to cap. A dangling
    link resolves to the path it names, and the write creates that file, as
    `write_text` would. With a link loop, non-strict `realpath` returns the
    path unresolved, and the `os.stat` in `_copy_existing_mode` raises
    `OSError` (ELOOP), which the CLI write-seam guards translate to exit 2. A
    plain path comes back unchanged.
    """
    if not target.is_symlink():
        return target
    return Path(os.path.realpath(target))


def resolve_or_absolute(path: Path) -> Path:
    """`path.resolve()`, or the absolute path unresolved when it cannot be resolved (#285).

    For the same-file comparisons the CLI and the plot make before a write.
    Non-strict `Path.resolve()` raises `RuntimeError` on a symlink loop before
    Python 3.13 (3.13+ returns the path), and those comparisons run ahead of
    every write seam, so `--out <link loop>` ended in a traceback at exit 1 on
    the interpreters CI runs. A path that cannot be resolved is no file, so it
    is compared by its name; the read or write that follows raises the
    `OSError` (ELOOP) the seams already report at exit 2.
    """
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(path))


def _copy_existing_mode(target: Path, tmp_path: Path) -> None:
    """Give *tmp_path* the permission bits of *target*, if *target* exists."""
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return
    os.chmod(tmp_path, mode)


def loads_json(text: str) -> Any:
    """`json.loads`, with every way bad input fails raised as a `JSONDecodeError` (#204).

    Every reader in this package caught `JSONDecodeError` only, and `json.loads`
    raises two other things on bad input: `RecursionError` on nesting deeper
    than the interpreter's stack allows (about 100,000 levels of ``[`` on
    3.11/3.12, which CI runs), and a plain `ValueError` for an integer literal
    past CPython's 4300-digit int-string limit. Both escaped as a traceback at
    exit 1, the code `corpus validate` uses for "findings", with no finding
    printed and the rows after it unchecked.

    Re-raised as a `JSONDecodeError` so each site's existing handler applies,
    exit 2 in the CLI and `malformed_json` in the validator. One helper is the
    point, as in llm-eval-harness#333: the next reader cannot catch one of the
    three and miss the others. A test pins that no other module calls
    `json.loads`.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise
    except RecursionError:
        raise json.JSONDecodeError("nested too deeply to parse", text, 0) from None
    except ValueError as e:
        raise json.JSONDecodeError(str(e), text, 0) from None
