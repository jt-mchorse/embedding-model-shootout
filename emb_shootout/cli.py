"""CLI:

    emb-shootout corpus build [--out path] [--module M ...]
    emb-shootout corpus validate <path> [--json]
    emb-shootout sweep run --provider P --corpus PATH [--queries N --seed N --output PATH]
    emb-shootout sweep aggregate [--results-dir results] [--out docs/benchmarks.md]
    emb-shootout sweep plot [--results-dir results] [--out-png PATH] [--out-svg PATH]

Kept dep-free where possible (argparse only). The provider adapters are
lazy-imported inside `_cmd_sweep_run` so the CLI loads without any of the
optional extras installed. The plot subcommand lazy-imports matplotlib so
the base CLI keeps loading without the `[plot]` extra installed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TextIO

from .corpus import DEFAULT_MODULES, build_corpus, unimportable_modules, write_jsonl
from .io_utils import (
    atomic_write_text,
    check_writable,
    loads_json,
    names_stdout,
    resolve_or_absolute,
    stderr_or_discard,
)


def _same_file(a: Path, b: Path) -> bool:
    """True when *a* and *b* name one file (#230), compared as #228 does.

    Resolved (`./x`, `sub/../x`, a symlink), and for paths that both exist by
    identity, which also catches a hard link and a case variant on a
    case-insensitive filesystem.

    A path that cannot be resolved (a symlink loop, #285) is compared by name,
    see `resolve_or_absolute`: the comparison must not raise ahead of the
    read or write that reports the loop.
    """
    if resolve_or_absolute(a) == resolve_or_absolute(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _is_result_input(out_path: Path, files: list[Path], results_dir: Path) -> bool:
    """True when *out_path* is (or would be read as) a result in *results_dir* (#230).

    A file the `*.json` glob found -- by any spelling `_same_file` catches, so
    a symlink to `hash.json` counts -- or a path the glob would find next run
    (`results/aggregate.json`, and the dotfile `results/.json`, whose empty
    suffix passes #220). Shared by `sweep aggregate` and `sweep plot` (#242),
    the two commands that read that glob.

    The parent is compared by `_same_file` too, not only as a resolved string
    (#250): `resolve()` keeps the operator's case, so `RES/.json` beside
    `--results-dir res` on a case-insensitive filesystem passed and landed in
    `res/`. The output itself need not exist, but its parent does whenever the
    write would land in the results dir, so identity catches the case variant.
    """
    resolved_out = resolve_or_absolute(out_path)
    return any(_same_file(out_path, p) for p in files) or (
        _same_file(resolved_out.parent, results_dir) and resolved_out.match("*.json")
    )


def _is_dir(path: Path) -> bool:
    """`path.is_dir()`, with a path the platform cannot stat counted as not a directory (#290).

    Before Python 3.13 `Path.is_dir` returns False only for a short list of
    errnos (missing, not a directory, a symlink loop) and re-raises the rest.
    A `--results-dir` component too long to stat (`ENAMETOOLONG`), or one
    under a directory the user may not search (`EACCES`), was therefore a
    traceback at exit 1 from `sweep aggregate` and `sweep plot`, where a
    missing directory was the usage error at exit 2. The stat goes inside a
    `try`, as #286 did for `_existing_text`: whatever the reason, a path that
    cannot be shown to be a directory is not one this command can read.
    """
    try:
        return path.is_dir()
    except OSError:
        return False


def _existing_text(out_path: Path) -> str:
    """What a destination already holds, for the marker checks; `""` if nothing to keep.

    Only a regular file is read (#281). `sweep aggregate` read `--out` for the
    table markers (#145, D-011; #193) with a bare `read_text`, and opening a
    FIFO for reading blocks until a writer opens it -- the only writer being
    this command, which had not got that far, so `--out <fifo>` never finished
    in either format. A FIFO, a device or a socket has no prose to preserve,
    and the writer writes straight through it (#279). `is_file` follows a
    symlink, as the writer does, and opens nothing.

    Missing, unreadable, or not UTF-8 is also `""`: the write that follows
    reports a genuinely unwritable path (#75), and a read failure here must not
    pre-empt that message with a different one.
    """
    try:
        # Inside the `try` (#286): `is_file` raises for a name too long to
        # stat (`/dev/fd/<4301 digits>`), which is the writer's error to report.
        if not out_path.is_file():
            return ""
        return out_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _refuse_result_input(flag: str, out_path: Path, results_dir: Path) -> int:
    sys.stderr.write(
        f"refusing to write {flag} {out_path}: it is (or would be read as) a result "
        f"file in --results-dir {results_dir}; write the output outside that directory\n"
    )
    return 2


def _status_stream(*destinations: Path | str | None) -> TextIO:
    """Where a command's one-line status goes: stdout, unless the artifact went there (#289).

    `--out /dev/stdout` is a destination (#282), and the status line printed
    after the artifact became part of what the consumer read: a corpus with a
    trailing row its own validator rejects, JSON with trailing text, an SVG
    that is no longer well-formed. When any destination names stdout
    (`io_utils.names_stdout`, the writers' own alias rule) the line goes to
    stderr instead, so stdout carries exactly the artifact. Any other
    destination leaves it on stdout, as before.
    """
    if any(d is not None and names_stdout(d) for d in destinations):
        return sys.stderr
    return sys.stdout


def _cmd_corpus_build(args: argparse.Namespace) -> int:
    modules = args.module or DEFAULT_MODULES
    out_path = Path(args.out)
    chunks = list(build_corpus(modules))
    # `build_corpus`'s docstring promises the skipped set is reported here
    # (#172); a mistyped `--module` used to vanish at exit 0.
    skipped = unimportable_modules(modules)
    for name in skipped:
        sys.stderr.write(f"skipped module {name!r}: it does not import on this interpreter\n")
    # Checked before the write (#260): an all-typo `--module` used to replace a
    # good corpus with a 0-byte file at exit 0 -- a file `corpus validate` calls
    # empty and `sweep run` refuses. Any cause of zero chunks counts, not only
    # an all-skipped module list: a module that imports but has no documented
    # members yields nothing too. The existing file is left untouched.
    if not chunks:
        sys.stderr.write(
            f"refusing to write {out_path}: the requested modules produced no chunks "
            "(an empty corpus is rejected by `corpus validate` and `sweep run`)\n"
        )
        return 2
    # An unwritable --out (a directory, read-only path, missing parent) otherwise
    # raised a raw OSError at exit 1, escaping the documented 0/1/2 exit-code
    # contract. #75 hardened this write path for the sibling subcommands
    # (corpus validate, sweep aggregate, sweep plot) but never touched
    # corpus build; main() has no global handler.
    try:
        count = write_jsonl(chunks, out_path)
    except OSError as e:
        sys.stderr.write(f"failed to write {out_path}: {e}\n")
        return 2
    summary = {
        "out": str(out_path),
        "chunk_count": count,
        "modules_requested": len(modules),
        "modules_skipped": skipped,
    }
    _status_stream(out_path).write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


def _cmd_corpus_validate(args: argparse.Namespace) -> int:
    """Lint a corpus JSONL; exit 0 clean / 1 findings / 2 I/O error (#45).

    Collecting-mode walk: surfaces every malformed row in one pass instead
    of failing fast like ``_read_corpus_jsonl`` (which is what ``sweep
    run`` invokes). Exit-code shape matches ``eval-harness validate`` in
    llm-eval-harness so consumers can chain validators uniformly. The
    human summary prints one stderr line per finding and a one-line totals
    row to stdout; ``--json`` emits the full ``ValidationReport`` dict.
    """
    from .validate import validate_corpus

    # Before reading (#230). An empty --out was dropped on truthiness below and
    # the report went to stdout at exit 0 (#228's shape), and an --out naming
    # the corpus replaced the file it had just linted with a one-line summary.
    if args.out is not None:
        if str(args.out).strip() == "":
            sys.stderr.write(f"--out must be non-empty; got {args.out!r}\n")
            return 2
        if _same_file(Path(args.out), Path(args.corpus)):
            sys.stderr.write(
                f"refusing to write --out {args.out}: it is the corpus being validated\n"
            )
            return 2
    try:
        report = validate_corpus(args.corpus)
    except FileNotFoundError as e:
        sys.stderr.write(f"corpus not found: {e}\n")
        return 2
    except OSError as e:
        sys.stderr.write(f"failed to read {args.corpus}: {e}\n")
        return 2
    except UnicodeDecodeError as e:
        # validate_corpus decodes lazily while iterating the file handle,
        # outside the per-row json.loads try. A non-UTF-8 byte raises
        # UnicodeDecodeError (a ValueError subclass, NOT an OSError), which the
        # narrow FileNotFoundError/OSError catches above miss — so it escaped as
        # a raw traceback at exit 1. A whole-file decode failure prevents reading
        # any row, so it's an I/O error (exit 2) like the siblings here, not a
        # per-row finding (#45/#75 contract; sibling of prompt-regression-suite#125).
        sys.stderr.write(f"failed to read {args.corpus}: not valid UTF-8: {e}\n")
        return 2

    if args.as_json:
        rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    else:
        # Findings go to stderr regardless of --out so the operator's diagnostic
        # channel is preserved even when stdout is captured to a file. Parity
        # with llm-eval-harness validate (#66), chunking_lab.validate (#45), and
        # prompt-snap validate (#59).
        for finding in report.findings:
            line_label = f"line {finding.line_no}" if finding.line_no else "file"
            sys.stderr.write(f"{line_label} [{finding.code}]: {finding.reason}\n")
        status = "ok" if report.ok else "fail"
        rendered = (
            f"{status}: {args.corpus} rows={report.n_rows} valid={report.n_valid} "
            f"findings={len(report.findings)}\n"
        )
    if args.out is not None:
        # An unwritable --out otherwise raised a raw OSError at exit 1 (#75),
        # mirroring the FileNotFoundError/OSError handling on the read above.
        try:
            atomic_write_text(args.out, rendered)
        except OSError as e:
            sys.stderr.write(f"failed to write {args.out}: {e}\n")
            return 2
    else:
        sys.stdout.write(rendered)
    return 0 if report.ok else 1


def _cmd_sweep_run(args: argparse.Namespace) -> int:
    # Lazy-import inside the command so loading the CLI doesn't pull in
    # provider modules whose optional deps may not be installed.
    from .providers import PROVIDER_REGISTRY
    from .queries import build_queries
    from .sweep import _format_quality, run_sweep

    if args.provider not in PROVIDER_REGISTRY:
        sys.stderr.write(
            f"unknown provider {args.provider!r}; choices: {sorted(PROVIDER_REGISTRY)}\n"
        )
        return 2

    try:
        corpus = _read_corpus_jsonl(Path(args.corpus))
    except FileNotFoundError as e:
        sys.stderr.write(f"corpus not found: {e}\n")
        return 2
    except (OSError, ValueError) as e:
        sys.stderr.write(f"failed to read {args.corpus}: {e}\n")
        return 2
    # `build_queries`/`run_sweep` raise ValueError on degenerate input — most
    # reachably `--queries 0`/negative (argparse takes any int, positivity is
    # enforced in `build_queries`). Left unguarded these escaped as a raw
    # traceback at exit 1; translate to a clean `error:` + exit 2 like the
    # corpus-read seam above and the aggregate/plot seams (#75/#77).
    out_path = Path(args.output)
    # The result JSON over the corpus it was measured on (#230): this exited 0
    # with the corpus gone. Refused before embedding, like the preflight below.
    if _same_file(out_path, Path(args.corpus)):
        sys.stderr.write(f"refusing to write --out {out_path}: it is the --corpus file\n")
        return 2
    # Before any embedding (#200): the write below comes after the provider has
    # embedded the whole corpus and every query, so an unwritable --out used to
    # bill a full sweep and then be refused.
    try:
        check_writable(out_path)
    except OSError as e:
        sys.stderr.write(f"failed to write {out_path}: {e}\n")
        return 2
    try:
        queries = build_queries(corpus, n=args.queries, seed=args.seed)
        embedder = _build_provider(PROVIDER_REGISTRY, args.provider)
        result = run_sweep(
            corpus, queries, embedder=embedder, k_values=(1, 5, 10), query_seed=args.seed
        )
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2

    # Translate an unwritable --output (parent is a file, an existing dir, a
    # read-only dir) into a clean `failed to write` line + exit 2 instead of
    # letting atomic_write_text's OSError escape as a raw traceback at exit 1.
    # This is the one write seam #75/#87 never reached; the sibling seams
    # (corpus build/validate, sweep aggregate) already honor the exit-2
    # write-failure contract (docs/architecture.md CLI exit codes 0/1/2).
    try:
        atomic_write_text(out_path, json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n")
    except OSError as e:
        sys.stderr.write(f"failed to write {out_path}: {e}\n")
        return 2
    _status_stream(out_path).write(
        # Direct index, not `.get(5, 0.0)` (#123): this command hardcodes
        # `k_values=(1, 5, 10)` above, so 5 is always present, and a default
        # here would silently print `recall@5=0.000` if that tuple ever changed.
        # A KeyError naming the missing key is the better failure.
        # Through the table's renderer (#178): a bare `.3f` here printed a
        # 1-in-4000 recall as `0.000` (#149's harm) and 0.9995 as `1.000`.
        f"{result.embedder_name}: recall@5={_format_quality(result.recall_at_k[5])} "
        f"NDCG@10={_format_quality(result.ndcg_at_10)} → {out_path}\n"
    )
    return 0


def _cmd_sweep_aggregate(args: argparse.Namespace) -> int:
    from .sweep import (
        TABLE_BEGIN_MARKER,
        SweepResult,
        aggregate_json,
        aggregate_markdown,
        splice_markdown_table,
    )

    results_dir = Path(args.results_dir)
    if not _is_dir(results_dir):
        sys.stderr.write(f"{results_dir} is not a directory\n")
        return 2
    files = sorted(results_dir.glob("*.json"))
    if not files:
        sys.stderr.write(f"no result JSON files found under {results_dir}\n")
        return 2
    # The output is never one of the inputs (#230). `--out results/hash.json`
    # replaced a measured result with the table at exit 0, and `--format json
    # --out results/aggregate.json` -- the `<path>.json` #193's refusal points
    # at -- wrote a file the next aggregate or plot over this directory reads
    # as a malformed result (exit 2 until deleted by hand). Refused before
    # anything is read or written: a file the glob found, or a path the glob
    # would find next time.
    out_path = Path(args.out)
    if _is_result_input(out_path, files, results_dir):
        return _refuse_result_input("--out", out_path, results_dir)
    # A hand-edited/truncated result file otherwise raised a raw
    # JSONDecodeError (or OSError) at exit 1 (#75) — name the bad file and
    # exit 2 per the usage contract. A valid-JSON-but-structurally-malformed
    # file (missing/wrong-typed field, non-object) escaped `from_dict` as a raw
    # KeyError/TypeError/AttributeError at exit 1; `from_dict` now raises a clean
    # ValueError for those, caught here alongside JSONDecodeError (#85).
    results = []
    for p in files:
        try:
            results.append(SweepResult.from_dict(loads_json(p.read_text(encoding="utf-8"))))
        except json.JSONDecodeError as e:
            sys.stderr.write(f"malformed result JSON in {p}: {e.msg}\n")
            return 2
        except ValueError as e:
            sys.stderr.write(f"malformed result JSON in {p}: {e}\n")
            return 2
        except OSError as e:
            sys.stderr.write(f"failed to read {p}: {e}\n")
            return 2
    # Rows from different query sets cannot share a table (#155, D-014); both
    # aggregators refuse them, and that is operator input, so exit 2.
    try:
        if args.format == "json":
            rendered = json.dumps(aggregate_json(results), indent=2, sort_keys=True) + "\n"
        else:
            rendered = aggregate_markdown(results)
    except ValueError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    if args.format == "json":
        # The splice below is the markdown arm's only. `--out` defaults to
        # `docs/benchmarks.md` for both formats, so `--format json` with no
        # `--out` -- #23's documented CI form -- replaced that whole file with
        # JSON at exit 0, deleting the prose #145 (D-011) protects (#193). A
        # destination carrying the table marker is a markdown artifact whose
        # prose the generator does not own; JSON never goes there.
        if TABLE_BEGIN_MARKER in _existing_text(out_path):
            sys.stderr.write(
                f"refusing to write --format json over {out_path}: it is a markdown "
                f"artifact carrying {TABLE_BEGIN_MARKER}; pass --out <path>.json\n"
            )
            return 2
    else:
        # Preserve the destination's non-generated prose when it marks a region
        # for us (#145, D-011). Before this, `--out docs/benchmarks.md` -- the
        # command that file's own opening paragraph tells the operator to run --
        # replaced all 44 lines with the 3-line table, deleting the
        # no-fabricated-benchmarks disclosure, and every test stayed green because
        # the snapshot lock checks CONTAINMENT. A file with no markers is written
        # as before, so a scratch `--out` is unaffected.
        existing = _existing_text(out_path)
        # More than one marker pair is a damaged region the splice cannot place
        # (#254): report it and leave the file alone rather than grow it.
        try:
            rendered = splice_markdown_table(existing, rendered)
        except ValueError as e:
            sys.stderr.write(f"refusing to regenerate {out_path}: {e}\n")
            return 2
    # An unwritable --out otherwise raised a raw OSError at exit 1 (#75).
    try:
        atomic_write_text(out_path, rendered)
    except OSError as e:
        sys.stderr.write(f"failed to write {out_path}: {e}\n")
        return 2
    _status_stream(out_path).write(f"aggregated {len(results)} results → {out_path}\n")
    return 0


def _cmd_sweep_plot(args: argparse.Namespace) -> int:
    from .plot import disambiguated_labels, render_pareto
    from .sweep import SweepResult

    results_dir = Path(args.results_dir)
    if not _is_dir(results_dir):
        sys.stderr.write(f"{results_dir} is not a directory\n")
        return 2
    files = sorted(results_dir.glob("*.json"))
    if not files:
        sys.stderr.write(f"no result JSON files found under {results_dir}\n")
        return 2
    # Neither chart is one of the inputs (#242), the check #230 gave `sweep
    # aggregate` over the same glob. `--out-png results/.json` (empty suffix,
    # so #220 passes it) wrote a PNG the next aggregate or plot read as a
    # malformed result, and `--out-svg results/latest` -- a symlink to
    # `hash.json` -- replaced a measured result with SVG, both at exit 0.
    # Refused before anything is read or written. An empty path is left to
    # render_pareto's own refusal (#228).
    for flag, out in (("--out-png", args.out_png), ("--out-svg", args.out_svg)):
        if out and _is_result_input(Path(out), files, results_dir):
            return _refuse_result_input(flag, Path(out), results_dir)
    # A hand-edited/truncated result file otherwise raised a raw
    # JSONDecodeError (or OSError) at exit 1 — name the bad file and exit 2 per
    # the usage contract, matching _cmd_sweep_aggregate (#75). A valid-JSON-but-
    # structurally-malformed file now raises a clean ValueError from `from_dict`,
    # caught here alongside JSONDecodeError instead of leaking a raw
    # KeyError/TypeError/AttributeError at exit 1 (#85).
    results = []
    for p in files:
        try:
            results.append(SweepResult.from_dict(loads_json(p.read_text(encoding="utf-8"))))
        except json.JSONDecodeError as e:
            sys.stderr.write(f"malformed result JSON in {p}: {e.msg}\n")
            return 2
        except ValueError as e:
            sys.stderr.write(f"malformed result JSON in {p}: {e}\n")
            return 2
        except OSError as e:
            sys.stderr.write(f"failed to read {p}: {e}\n")
            return 2

    if args.out_png is None and args.out_svg is None:
        sys.stderr.write("must provide at least one of --out-png or --out-svg\n")
        return 2

    try:
        frontier, png_path, svg_path = render_pareto(
            results,
            out_png=args.out_png,
            out_svg=args.out_svg,
            title=args.title,
        )
    except RuntimeError as exc:  # matplotlib missing
        sys.stderr.write(f"{exc}\n")
        return 3
    except ValueError as exc:
        # Incomparable rows (#167) -- the refusal `sweep aggregate` already maps
        # to exit 2 -- and any other bad-input refusal from the frontier.
        sys.stderr.write(f"error: {exc}\n")
        return 2
    except OSError as exc:
        # The fourth write seam: render_pareto does p.parent.mkdir(...) +
        # fig.savefig(p, ...), either of which can raise OSError on an unwritable
        # --out-png/--out-svg (parent is a file, a read-only dir, ...). The three
        # sibling write seams (corpus build/validate, sweep aggregate) already
        # translate OSError to exit 2 (#75/#77/#85/#87/#90); this one was skipped,
        # so it leaked a raw traceback at exit 1 in violation of the documented
        # 0 / 1 / 2 contract (docs/architecture.md).
        sys.stderr.write(f"failed to write plot: {exc}\n")
        return 2

    # The chart's labels, not bare names (#232). `embedder_name` is not unique
    # (#69, #151): two runs of one provider printed `"frontier": ["x"]` while
    # the chart beside it said `x #1`, naming both points at once. Matched by
    # identity, as the chart matches frontier membership; a collision-free set
    # gets the bare names, unchanged.
    label_of = {
        id(r): label for r, label in zip(results, disambiguated_labels(results), strict=True)
    }
    summary = {
        "results": len(results),
        "frontier_size": len(frontier),
        "frontier": [label_of[id(r)] for r in frontier],
        "png": str(png_path) if png_path else None,
        "svg": str(svg_path) if svg_path else None,
    }
    _status_stream(png_path, svg_path).write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


def _build_provider(registry: dict, name: str) -> object:
    """Construct provider *name*, any failure a ValueError naming it (#202).

    A provider constructor makes no paid request, so whatever it raises is
    setup: a missing optional extra (`ImportError`), a missing API key (the
    SDK client's own error, e.g. `openai.OpenAIError`), or a model that cannot
    be loaded. None of those is a `ValueError`, so each escaped `sweep run`'s
    `except ValueError` as a traceback at exit 1, a code the command does not
    define. Same seam llm-eval-harness#338 closed for its judge client.
    """
    try:
        return registry[name]()
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"could not set up provider {name!r}: {type(e).__name__}: {e}") from e


def _read_corpus_jsonl(path: Path) -> list:
    """Read a corpus JSONL produced by `corpus build` and adapt to CorpusChunk."""
    from .sweep import CorpusChunk
    from .validate import first_lone_surrogate

    chunks: list[CorpusChunk] = []
    seen_ids: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            # Fail-fast, but with line context instead of a raw
            # JSONDecodeError/KeyError (#75): the `sweep run` path reads here
            # without the collecting-mode `validate_corpus`, so a malformed row
            # otherwise escaped as a traceback at exit 1. Callers translate this
            # ValueError to a clean `error:` + exit 2.
            try:
                obj = loads_json(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e.msg}") from e
            if not isinstance(obj, dict) or "chunk_id" not in obj or "text" not in obj:
                raise ValueError(
                    f"{path}:{line_no}: row must be a JSON object with chunk_id and text fields"
                )
            # Mirror `validate_corpus`'s per-row schema (`validate._validate_row`,
            # the `non_string_`/`empty_` codes): this fail-fast reader — the one
            # `sweep run` uses instead of the collecting validator — checked only
            # presence, so a non-string `text` reached `_word_spans`' regex and
            # raised a raw `TypeError` at exit 1 (and a non-string `chunk_id`
            # silently produced a wrong-typed id / could crash the retrieval sort
            # tiebreak). Reject both here so the two loaders agree on a valid row
            # and the exit-2 contract (#75) holds.
            for corpus_field in ("chunk_id", "text"):
                value = obj[corpus_field]
                if not isinstance(value, str):
                    raise ValueError(
                        f"{path}:{line_no}: field {corpus_field!r} must be a string, "
                        f"got {type(value).__name__}"
                    )
                if value == "":
                    raise ValueError(f"{path}:{line_no}: field {corpus_field!r} must not be empty")
                # #176's rule, which #177 added to `validate_corpus` only (#189).
                # A lone surrogate loads from JSON, and an HTTP provider SDK
                # escapes it rather than failing, so the whole corpus was
                # embedded -- and billed -- before `fingerprint_corpus` raised a
                # raw UnicodeEncodeError at exit 1.
                hit = first_lone_surrogate(value)
                if hit is not None:
                    raise ValueError(
                        f"{path}:{line_no}: field {corpus_field!r} contains the lone "
                        f"surrogate U+{hit[1]:04X} at index {hit[0]}; it cannot be "
                        "encoded as UTF-8"
                    )
            # `duplicate_chunk_id` was the one `validate_corpus` finding code
            # this reader didn't have, because #75 unified the *row-level*
            # checks and uniqueness is a file-level property — exactly the kind
            # a row-by-row parity pass misses (#117).
            #
            # It is not cosmetic: retrieval scoring is id-equality
            # (`q.expected_chunk_id in retrieved_ids[:k]` for recall@k, and the
            # `cid == q.expected_chunk_id` rel vector for NDCG@10), and
            # `build_queries` takes each query's `expected_chunk_id` from the
            # chunk its snippet came from. A second chunk carrying that id gets
            # credited for retrieving the *wrong text*: measured, recall@1 rose
            # from 0.9600 to 0.9667 on a corpus whose only change was
            # duplicating one id. `corpus validate` already failed such a file
            # while `sweep run` benchmarked it and wrote an artifact at exit 0.
            #
            # Message names both lines, mirroring `validate_corpus`'s finding.
            # Callers' `except (OSError, ValueError)` maps this to exit 2.
            chunk_id = obj["chunk_id"]
            if chunk_id in seen_ids:
                raise ValueError(
                    f"{path}:{line_no}: duplicate chunk_id {chunk_id!r}; first seen at line "
                    f"{seen_ids[chunk_id]}; chunk_id must be unique within a corpus"
                )
            seen_ids[chunk_id] = line_no
            chunks.append(CorpusChunk(chunk_id=chunk_id, text=obj["text"]))
    return chunks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emb-shootout")
    sub = parser.add_subparsers(dest="cmd", required=True)

    corpus = sub.add_parser("corpus", help="Corpus management")
    corpus_sub = corpus.add_subparsers(dest="corpus_cmd", required=True)
    build = corpus_sub.add_parser("build", help="Build the stdlib corpus to JSONL")
    build.add_argument(
        "--out", default="data/corpus.jsonl", help="Output JSONL path (default: %(default)s)"
    )
    build.add_argument(
        "--module",
        action="append",
        help="Restrict to a single module (repeatable). Defaults to the curated list.",
    )
    build.set_defaults(func=_cmd_corpus_build)

    validate = corpus_sub.add_parser(
        "validate",
        help=(
            "Lint a corpus JSONL; report every malformed row in one pass "
            "(exit 0 clean / 1 findings / 2 I/O error)."
        ),
    )
    validate.add_argument("corpus", help="Corpus JSONL path (e.g. data/corpus.jsonl).")
    validate.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the report as JSON instead of the human-readable summary.",
    )
    validate.add_argument(
        "--out",
        default=None,
        help=(
            "Write the rendered output to this path instead of stdout. Parent dirs "
            "are auto-created via emb_shootout/io_utils.atomic_write_text. Parity "
            "with llm-eval-harness validate --out (#66), chunking-strategies-lab "
            "validate --out (#45), and prompt-snap validate --out (#59). Findings "
            "still print to stderr in human-readable mode even when --out is set, "
            "so the operator's diagnostic channel is preserved."
        ),
    )
    validate.set_defaults(func=_cmd_corpus_validate)

    sweep = sub.add_parser("sweep", help="Embedder sweep")
    sweep_sub = sweep.add_subparsers(dest="sweep_cmd", required=True)

    run = sweep_sub.add_parser("run", help="Run the sweep against one provider")
    run.add_argument(
        "--provider",
        required=True,
        help="Provider name; one of hash | openai | voyage | cohere | bge | nomic",
    )
    run.add_argument("--corpus", required=True, help="Corpus JSONL path (from `corpus build`)")
    run.add_argument("--queries", type=int, default=200, help="Query count (default: %(default)s)")
    run.add_argument(
        "--seed", type=int, default=42, help="Query-construction seed (default: %(default)s)"
    )
    run.add_argument(
        "--out",
        "--output",
        dest="output",
        required=True,
        help=(
            "Output JSON path (e.g. results/openai.json). Accepts both `--out` "
            "(cookbook convention used by `corpus build` and `sweep aggregate`) "
            "and `--output` (the pre-#25 spelling, kept for back-compat)."
        ),
    )
    run.set_defaults(func=_cmd_sweep_run)

    aggregate = sweep_sub.add_parser(
        "aggregate", help="Combine result JSONs into a markdown table or aggregated JSON"
    )
    aggregate.add_argument(
        "--results-dir", default="results", help="Directory of result JSONs (default: %(default)s)"
    )
    aggregate.add_argument(
        "--out",
        default="docs/benchmarks.md",
        help=(
            "Output path (default: %(default)s, the markdown artifact). With "
            "--format json pass --out <path>.json: JSON is refused over a file "
            "carrying the generated-table marker."
        ),
    )
    aggregate.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown). JSON is for programmatic CI consumers.",
    )
    aggregate.set_defaults(func=_cmd_sweep_aggregate)

    plot = sweep_sub.add_parser("plot", help="Render the cost-vs-recall@5 Pareto plot")
    plot.add_argument(
        "--results-dir", default="results", help="Directory of result JSONs (default: %(default)s)"
    )
    plot.add_argument("--out-png", help="Output PNG path (e.g. docs/pareto.png)")
    plot.add_argument("--out-svg", help="Output SVG path (e.g. docs/pareto.svg)")
    plot.add_argument("--title", help="Override the figure title (auto-chosen by default)")
    plot.set_defaults(func=_cmd_sweep_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Around the parse as well as the command (#293): argparse writes a usage
    # error to `sys.stderr`, and with none it printed the usage line on stdout.
    with stderr_or_discard():
        parser = _build_parser()
        args = parser.parse_args(argv)
        return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
