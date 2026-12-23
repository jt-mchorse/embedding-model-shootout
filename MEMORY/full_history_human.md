# Session History (human-readable)

Chronological log of work sessions. Most recent first below the divider.

---

## 2026-05-19 — Issue #11: snapshot test for docs/benchmarks.md aggregator output
**Duration:** ~20 min · **Branch:** `session/2026-05-19-1515-issue-11` · **PR:** #12

- Added `tests/test_benchmarks_md_snapshot.py` (2 tests). Loads every `results/*.json` into `SweepResult` instances exactly as the CLI's aggregate subcommand does, calls `emb_shootout.sweep.aggregate_markdown(results)`, and asserts the produced header + separator + data block appears verbatim inside `docs/benchmarks.md`. A header-signature presence guard ensures the table can't be silently dropped from the file.
- The committed `docs/benchmarks.md` numbers are already indirectly locked by `test_readme_snapshot.py` (via `results/hash.json`). This new test closes the orthogonal gap — **aggregator-format drift** — that would silently desync `docs/benchmarks.md` from the CLI's actual output if column order, decimal precision, sort key, or separator alignment ever changed.
- Failure messages name the regen command (`emb-shootout sweep aggregate --results-dir results --out docs/benchmarks.md`) and a `git diff` hint. Tamper-verified by flipping `recall@5` `0.520 → 0.999` in `docs/benchmarks.md`; the substring assertion fires with the full aggregator output printed inline so the operator can copy-paste-fix.

**Why this work, this session:** Third snapshot test in this repo's lineage (after the README snapshot and the rag-production-kit eval/rewriter snapshots), all enforcing the portfolio's "no fabricated benchmarks" rule structurally. `docs/benchmarks.md` is the operator-facing artifact that real-provider rows will land into, and its rendering needed the same protection the README already has on its prose quotes.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Both this repo's documentation artifacts (README Takeaways + docs/benchmarks.md table) are now drift-locked. Continue the multi-issue loop into the next zero-issue repo (chunking-strategies-lab is next in §8).

## 2026-05-19 — Issue #4: honest narrative takeaway in README
**Duration:** ~45 min · **Branch:** `session/2026-05-19-issue-04`

- Rewrote `What this is` to drop the corpus-PR framing (issue #1 is closed and so are #2, #3, #5) and replace it with a present-tense four-bullet picture of what the repo actually ships today: corpus, sweep harness, Pareto frontier, reproducer.
- Added a `Takeaways (so far)` section grounded only in `results/hash.json`. Quotes recall@1/5/10 = 0.320/0.520/0.620, NDCG@10 = 0.449, corpus embed ~429 ms, query p95 = 0.017 ms, 12,010 chunks × 50 seeded queries, $0/M tokens. Refuses to make any cross-provider winner claim until the operator commits real-provider JSONs.
- Wired `tests/test_readme_snapshot.py` (7 tests) to lock the Takeaways quotes to `results/hash.json` so the prose can't drift from the measurement. Same hygiene pattern as the seven sister PRs landed across the portfolio on 2026-05-18.

**Why this work, this session:** Issue #4 was the last open priority:med across the portfolio after the 2026-05-18 PR review pass merged four other repos' README cleanups; the build-sequence tie-break picked embedding-model-shootout (#5) over chunking-strategies-lab (#6).

**Open questions / blockers:** None. The real-provider results table will arrive when the operator commits a `results/<provider>.json`; the harness is wired, the queries are deterministic, the snapshot test will fail until the README catches up.

**Next session:** Either chunking-strategies-lab #11 (the snapshot test currently has a CI failure on PR #12 because `results/` is gitignored) or a demo-capture issue if the autonomous run can produce a usable asset.

## 2026-05-14 — Issue #1: pick corpus + ship reproducible loader
**Duration:** ~50 min · **Branch:** `session/2026-05-14-1430-issue-01`

- Picked the corpus: **CPython standard-library docstrings** (PSF
  License, zero network/auth, semantically dense, stable per Python
  version). One chunk per documented stdlib member.
- Shipped `emb_shootout.corpus` with a curated 142-module list that
  produces **12,010 chunks** on CPython 3.14 (cleared the ≥10k
  acceptance bar). Loader treats `__all__` as the authoritative
  re-export list so `json.JSONEncoder` and friends emit cleanly even
  though their `__module__` is `json.encoder`.
- `emb-shootout corpus build` CLI; deterministic JSONL output.
- `docs/corpus.md` documents the choice, the license, the provenance
  fields, and the exact reproduction command.
- 15 tests, 100% coverage on `emb_shootout/`. Real CI (ruff + pytest
  matrix py3.11/3.12).
- Two decisions recorded: corpus is reproducible from source not
  committed as data (D-002), and the chunk shape is one stdlib member
  = one chunk (D-003).

**Why this work, this session:** Issue #1 locks the corpus and chunk
shape that #2's model sweep will measure against. The chunk shape
(`chunk_id`, `text`, `module`, `qualname`, `kind`, `source`) is now a
hard contract.

**Open questions / blockers:** None. Model sweep methodology will be
locked when #2 ships.

**Next session:** Issue #2 (benchmark across ≥5 embedding models)
sits cleanly on top of `data/corpus.jsonl`.

## 2026-05-15 — Issue #2: Embedding model sweep with 6 providers
**Duration:** ~80 min · **Branch:** `session/2026-05-15-2032-issue-02`

- Shipped `emb_shootout/sweep.py`: `Embedder` Protocol (D-004), `CorpusChunk`/`Query`/`SweepResult` dataclasses, `cosine` + `ndcg_at_k` + `percentile` math (textbook-tested), `retrieve_top_k` cosine retrieval, `run_sweep()` end-to-end (embed → retrieve → score), `aggregate_markdown()` cross-provider table renderer.
- Shipped `emb_shootout/queries.py`: deterministic verbatim-snippet query construction from the corpus (D-005). Seed pins reproducibility; corpus + queries always in sync.
- Shipped six provider modules under `emb_shootout/providers/`: `HashEmbedderProvider` (dep-free, hermetic CI), plus `OpenAIProvider`, `VoyageProvider`, `CohereProvider`, `BGEProvider`, `NomicProvider` — each lazy-imports its SDK behind a respective optional extra (`[openai]`, `[voyage]`, `[cohere]`, `[sbert]`).
- Extended CLI: `emb-shootout sweep run --provider X` writes per-provider JSON; `emb-shootout sweep aggregate` merges them into `docs/benchmarks.md` (D-007).
- Verified end-to-end: `emb-shootout sweep run --provider hash --queries 50` against the 12,010-chunk corpus yields `recall@5=0.52 NDCG@10=0.45` — committed as `results/hash.json` baseline so the table format is visible. Real-provider rows land when the operator runs them.
- 23 new hermetic tests + 15 from #1 = 38/38 passing. All three #2 acceptance bullets met explicitly.
- Backfilled README "Sweep harness (#2 · this PR)" section + rewrote `docs/benchmarks.md` with the hash baseline + reproduction commands.

**Why this work, this session:** The model sweep is the central deliverable of this repo — without it, the corpus from #1 is preparation work. Shipping all six providers behind one Protocol means the operator's "run the sweep" workflow is one CLI invocation per provider, results compose via the aggregator, and the comparison numbers are apples-to-apples by construction (D-005's seeded queries).

**Open questions / blockers:** The five real-provider rows in `docs/benchmarks.md` are pending operator API runs (each provider needs its own key + budget). The harness is ready; the operator decides when to spend.

**Next session:** None at the highest priority for this repo. The natural next work is the Pareto-frontier plot mentioned in §2 — that's a separate issue to file once the operator has at least two real-provider rows committed.

## 2026-05-16 — Issue #3: Pareto frontier plot (cost vs. recall@5)
**Duration:** ~60 min · **Branch:** `session/2026-05-16-2312-issue-3`

- Shipped `emb_shootout/pareto.py`: pure-Python `pareto_frontier(results)` selecting non-dominated points on (cost_per_million_tokens, recall@5), with explicit tie semantics — identical points stay on the frontier (dropping ties silently would hide co-located providers from the plot), and a point that is no-worse on both axes plus strictly-better on at least one dominates. Dep-free, so it tests in the standard CI matrix without pulling in matplotlib.
- Shipped `emb_shootout/plot.py`: matplotlib renderer (lazy-imported, behind a new `[plot]` extra). Non-frontier points plot in muted grey, frontier in red with black outline; the connecting dashed polyline draws only when ≥2 distinct frontier coordinates exist. The figure title is auto-chosen — single point, all-co-located, or the canonical "Cost vs recall@5 — Pareto frontier highlighted in red" — so a thin dataset doesn't pretend to be more than it is. Axis padding clamps recall@5 to ≤1.0.
- Extended CLI: `emb-shootout sweep plot --results-dir results --out-png docs/pareto.png --out-svg docs/pareto.svg` (lazy-imports the renderer so the CLI loads without the `[plot]` extra installed). Emits a JSON summary with the frontier members for scriptable inspection.
- Generated the real plot from the committed `results/hash.json`. Today it's a single hash-baseline point at (cost=$0.000, recall@5=0.520) — that's exactly what's in the data, and the figure title says so. Committed `docs/pareto.png` (47KB) and `docs/pareto.svg` (37KB). When the operator commits real-provider JSONs, this same image regenerates with multiple points and a visible frontier curve.
- 26 new tests: 15 frontier-math unit tests (empty, single, dominated, two-non-dominated, middle-dominated, identical-points, tie-on-cost, tie-on-recall, sort order, missing recall@5, real hash baseline, parametrized size bound) and 11 plot integration tests (PNG/SVG writes, parent-dir creation, single-output variants, no-output rejection, empty-results rejection, dominated-point exclusion, CLI subcommand wiring across success + four error paths). Plot tests use `pytest.importorskip("matplotlib")` so the standard CI matrix without extras still passes. Full suite 64/64. Ruff clean.
- README "Pareto frontier (cost vs. recall@5)" subsection added under Benchmarks/Results with the embedded image, the honest single-point caveat, and the regeneration command. D-008 records the axis choice and the dep-free-frontier + matplotlib-behind-extra split (parallel to D-004's provider-extras pattern).

**Why this work, this session:** Issue #3 was the lowest-numbered unblocked priority:med issue in this repo, and it sits naturally on top of #2's `SweepResult` shape — every field the plot needs (cost, recall@5, embedder_name) was already locked. Closing #3 with one new decision (D-008) ships the third of three acceptance criteria with real data, no fabricated points, and keeps the dep-free posture of the core package intact.

**Open questions / blockers:** Plot has one point until real-provider runs land. The renderer is built and tested for the multi-point case; no further code change is needed when the operator commits e.g. `results/openai.json`.

**Next session:** Loop to a different portfolio repo per the multi-issue session prompt. Remaining work in this repo is documentation-shaped (#4 narrative README, #5 reproducer notebook) and `priority:med`/`priority:low`, so a different repo's `priority:high` queue is the better next target.

## 2026-05-18 — Issue #5: Reproduction notebook
**Duration:** ~30 min · **Branch:** `session/2026-05-18-issue-05` · **PR:** #9

- Shipped `notebooks/reproduce.ipynb`: top-to-bottom regeneration of every artifact currently committed in the repo (corpus → query set → hash baseline sweep → markdown table → Pareto frontier) with cell-level commentary linking each step to its D-NNN. Output cells committed empty so a clean re-run produces a meaningful diff.
- Shipped `notebooks/_verify.py` (executable twin) and `notebooks/_build_notebook.py` (regenerates the `.ipynb` from a static Python cell spec so the notebook is diffable in code review, not as hand-edited JSON).
- Five shape tests in `tests/test_reproduce_notebook.py`: valid Jupyter JSON, canonical imports present, ≥5 code cells, no cached outputs, `_verify.py` runs end-to-end. Suite total 69 (was 64).
- README gains a Reproduce section under Quickstart pointing at both forms.
- No new D-NNN — this is pure reproducibility infrastructure, no tradeoff worth recording.

**Why this work, this session:** Low-priority backlog item, but ~30 minutes of contained work and a real value-add (the notebook was advertised as future work in the README). Closes one of the three remaining "open" items in the embedding-model-shootout repo.

**Open questions / blockers:** PR explicitly notes that direct Jupyter execution is *not* exercised in CI — the script form is the honest minimal contract; adding nbconvert+jupyter to dev deps to execute the notebook in CI would trade the dep-free posture for one test.

**Next session:** With 9 issues fully closed tonight (plus 1 skipped + 1 partial), wrapping is the right call. The remaining backlog is the data-blocked #4 here and the larger 70-min mcp-server-cookbook #5 Python parity.

## 2026-05-18 — Issue #5 (continuation): Unblock PR #9 lint
**Duration:** ~10 min · **Branch:** `session/2026-05-18-issue-05` · **PR:** [#9](https://github.com/jt-mchorse/embedding-model-shootout/pull/9) (ready, awaiting CI re-run)

- Added a `[tool.ruff.lint.per-file-ignores]` block to `pyproject.toml` that ignores E402 in `*.ipynb`. The five lint failures on PR #9 were all from `notebooks/reproduce.ipynb` cell 3 where the cell does `sys.path.insert(0, str(ROOT))` before the project imports — a standard notebook idiom for "make this runnable from a fresh clone", not a real smell. Production `.py` code still gets the E402 check.
- All other CI jobs were already green (tests 3.11 + 3.12 + memory-check); this was the only blocker.

**Why this work, this session:** Phase A auto-review left this PR commented with a clear lint blocker; rather than starting fresh work, the higher-leverage move was the small fix that gets a working PR over the merge line.

**Open questions / blockers:** None — pending CI re-run on the workflow.

**Next session:** Continue the multi-issue loop; next target is mcp-server-cookbook PRs #13 and #14 (both need rebase against main after this session's #12 merge).

## 2026-05-20 — Issue #13: lock emb_shootout public surface
**Duration:** ~25 min · **Branch:** `session/2026-05-20-0317-issue-13`

- Added `tests/test_public_surface.py` (4 standalone + 4 parametrized submodule anchors = 8 test items) and `__version__ = "0.0.1"` on the package. Locks five axes: `__version__` semver, every `__all__` entry bound and non-None, `__all__` ↔ AST-parsed `from .X import` bidirectional agreement (filter `level >= 1`), README's quoted `emb_shootout.pareto.pareto_frontier` dotted path resolves to a callable, and one anchor per *re-exported* submodule. `cli`/`pareto`/`plot` are intentionally excluded from the anchor list — they're dotted-path-only by design, and re-exporting them at the top level would expand the public surface without a deliberate decision.
- Tamper-verified four of five axes locally: bad version → axis (1); drop `"Chunk"` from `__all__` → axis (3); rename `pareto.py` → `pareto_renamed.py` → axis (4) fires with `ModuleNotFoundError`; alias-rename `HashEmbedderProvider as HashEmbedderProviderV2` → axis (5)[providers].
- Full suite 86/86 (was 78; +8 new).

**Why this work, this session:** Fifth strike of the portfolio-wide public-surface hygiene pattern. Adapts cleanly to this repo's split between re-exported and dotted-path-only submodules — the README quotes one dotted path by name (`emb_shootout.pareto.pareto_frontier`), so locking it is the natural fourth axis here, replacing the "README quickstart imports" axis used in the four prior repos (this README's quickstart uses CLI commands instead of Python imports).

**Open questions / blockers:** None — PR ready for review.

**Next session:** Continue the loop into `chunking-strategies-lab`, then `python-async-llm-pipelines`, then the Python example in `mcp-server-cookbook`.

## 2026-05-21 — Issue #15: 60-second demo capture script
**Duration:** ~30 min · **Branch:** `session/2026-05-21-1910-issue-15` · **PR:** #16

- Added `scripts/capture_demo.sh` driving the repo's three highest-leverage surfaces — `emb-shootout corpus build --module json` → `sweep run --provider hash` → `sweep aggregate --out <tmp>.md` then `cat` the rendered table — end-to-end on a fresh clone with no API key and no network. `CAPTURE_PACE_SECONDS` (default 2 for recording, 0 for CI), `CAPTURE_DEMO_MODULE`, and `CAPTURE_DEMO_QUERIES` env knobs let JT vary recordings across takes without editing the script. Per-run tempdir trapped on EXIT/INT/TERM so concurrent runs and the smoke test don't collide.
- Added `tests/test_capture_demo_smoke.py` (4 tests) that runs the script with `PACE=0` in CI and asserts each surface's distinctive output line (corpus JSON summary keys, `recall@5=` line, aggregator markdown header), plus the executable bit + existence pin. The header assertion is belt-and-braces with `test_benchmarks_md_snapshot.py` — if the aggregator format drifts, both tests fire.
- README "Demo" section replaces the `*60-second demo pending — depends on issue #2.*` placeholder with one paragraph framing the three surfaces plus the recording-vs-headline distinction (single-module corpus is for tempo; the floor numbers stay locked in `docs/benchmarks.md` and the Takeaways section). 90/90 tests pass, ruff clean.

**Why this work, this session:** Sixth repo to land the `scripts/capture_demo.sh` pattern after the four sister-repo PRs landed today (llm-eval-harness, prompt-regression-suite, llm-cost-optimizer, rag-production-kit) — closing the README "Demo" gap that's the last unchecked item on the six-item v0.1 quality bar for this repo. The repo had zero open issues at session start, so the issue itself was filed against the §2 quality-bar gap before any code.

**Open questions / blockers:** None. The capture is hermetic so it can be re-recorded any time without coordination.

**Next session:** Pick the next stale repo per Phase A selection rules.

## 2026-05-22 — Honesty fix: hash baseline is word-bigrams, not character-bigrams (#17)

**Duration:** ~25 min. **Issue:** [#17](https://github.com/jt-mchorse/embedding-model-shootout/issues/17). **PR:** TBD.

The README's `## Takeaways (so far)` section described the dep-free hash baseline three times as character-bigrams ("a SHA-256 bag-of-character-bigrams projection", "preserves character n-gram overlap", "doing no better than character-overlap"). The code in `emb_shootout/providers/hash_embedder.py` tokenizes on whitespace (`text.lower().split()`) and then joins n-gram-sized windows of those tokens — i.e. word-bigrams. For a research-flavored repo whose opening paragraph promises the opposite of "published shootouts hide their corpus, vary their k", a wrong description of the baseline is exactly the credibility leak the repo can't afford.

I picked the cheap, reversible direction: fix the prose to match the code, not the other way around. The committed `results/hash.json` numbers, the existing snapshot tests (recall@k, NDCG, latency, corpus count, query count, methodology decision IDs), and the provider name (`hash-embedder-128d-ngram2`) all stand unchanged. To prevent the drift from recurring, `HashEmbedderProvider` now exposes a structured `self.tokenizer = "word"` attribute and validates the kwarg — any future character-n-gram variant has to ship as its own provider per D-007 (one JSON per provider, aggregator merges). A new snapshot test indexes into that attribute and asserts the Takeaways prose uses the matching descriptor: required "word-bigrams / word n-gram overlap / word-overlap", forbidden "character-bigrams / character n-gram overlap / character-overlap". If anyone re-introduces the wrong wording, the test fails before merge.

Why prioritized: this is the first session after v0.1 reached "all twelve repos shipped" cadence. The portfolio's pending open issues are all `[demo]` priority:low waiting on real screencast capture; the protocol's Phase A step 5 fall-through for that case is "file one issue that fills in real README content, then work on it." A factual correction to the README's narrative qualifies and is hermetic. Open questions / followups: none. The same prose-vs-code drift could exist in any other repo whose README claims something its source code subtly doesn't do; a portfolio-wide audit pass is worth doing, but each repo's audit is its own ~20-min session, not bundled.

## 2026-05-22 — Issue #19: architecture doc reflects all six shipped layers, not the corpus-PR-only pre-shipping state

**Duration:** ~30 min. **Issue:** [#19](https://github.com/jt-mchorse/embedding-model-shootout/issues/19). **PR:** [#20](https://github.com/jt-mchorse/embedding-model-shootout/pull/20).

`docs/architecture.md` was committed alongside the corpus PR (issue #1) and never reframed when issues #2 (sweep harness), #3 (Pareto frontier), #5 (notebook reproducer), #11 (benchmarks-md aggregator + snapshot), #13 (public-surface lock), and #15 (capture script) shipped over the following months. The L3 section title still said "Shipped (this PR — issue #1)", the mermaid diagram marked the sweep / queries / metrics / Pareto layers as `pending` (the yellow `classDef pending`) while `results/hash.json`, `docs/benchmarks.md`, and the `emb_shootout/{sweep,pareto,plot}.py` modules had been on disk and exercised by CI for months. The bottom-of-doc "Pending" section described shipped surfaces as future work. The root README was already correct (locked by `tests/test_readme_snapshot.py`); only `docs/architecture.md` had drifted.

Rewrote the diagram to a steady-state pipeline: every shipped surface in green; only the paid-provider sweeps (OpenAI / Voyage / Cohere / BGE / Nomic, which need API keys) and the matplotlib renderer (behind the `[plot]` extra) stay yellow, because both are *wired* end-to-end but require operator-supplied inputs. Each diagram node carries its origin issue annotation as a `(#NN)` token. Replaced the bullet-point "Components shipped" with a richer enumeration covering every public Python module (`corpus`, `queries`, `sweep`, `providers`, `pareto`, `plot`, `cli`) plus the notebook reproducer and the capture script. Replaced "Pending" with "What's still operator-supplied" naming exactly what genuinely needs operator action: paid-provider sweeps, the second-point-on-the-Pareto-frontier rendering, and the 60-second walkthrough binary (`docs/demo.{gif,mp4}` tracked by #16; the capture script itself shipped in #15). Dropped the "this PR — issue #1" framing — the doc is now a steady-state reference.

Lock-against-drift: `tests/test_architecture_doc.py` is the Python sister of `mcp-server-cookbook`'s `tools/check-architecture-doc.{mjs,test.mjs}` (also landed this session in PR #23) and of `nextjs-streaming-ai-patterns` / `ai-app-integration-tests`'s `test/architecture-doc.test.ts` (vitest). Three invariants: every backtick-quoted `emb_shootout/...`, `results/...`, etc. path token resolves on disk; every closed-feature-issue in `KNOWN_SHIPPED_ISSUES = (1, 2, 3, 5, 11, 13, 15)` is referenced at least once; banned phrases (`this pr`, `pending issue`, `*(unfiled)*`, `to-be-filed`) are absent. Three additional belt-and-braces hard-pin tests lock `BANNED_PHRASES`, `KNOWN_SHIPPED_ISSUES`, and `RESOLVABLE_PREFIXES` to their exact contents so a future loose edit of the test that drops one entry fails immediately. Tamper-verified three ways (reinject "this PR" in the title; remove all three `#2` references; add a quoted `emb_shootout/nonexistent.py`); each fires the relevant assertion with the specific drift quoted in the error message. Full suite 99 / 99 (was 92; +7 new, no existing test changed); `ruff check . && ruff format --check .` clean.

Twelfth post-v0.1 drift fix in the portfolio pattern, third architecture-doc lock test in this session. Same family: one part of the docs claims a state the rest of the repo contradicts. The portfolio now has six repos with an architecture-doc lock test (the three from this session + two earlier).

**Why this work, this session:** Loop iteration in a day session. Earlier in the session, the same drift pattern was fixed in three other repos (`nextjs-streaming-ai-patterns`, `ai-app-integration-tests`, `mcp-server-cookbook`); this is the natural fourth strike. Filed as a fresh `priority:med` issue mid-session per the session prompt's "If the repo has zero open issues, file one issue that fills in real README content for that repo per §2 spec" handling, generalized to "architecture doc" since the README was already correct.

**Open questions / blockers:** None — PR opened ready for review.

**Next session:** Loop forward to another zero-issue repo missing an architecture-doc lock test; `chunking-strategies-lab` (build sequence position 6) is the natural next target if pace allows.

## 2026-05-23 — Architecture-doc active-decision-range axis (#21)

**Duration:** ~15 min. **Issue:** [#21](https://github.com/jt-mchorse/embedding-model-shootout/issues/21). **PR:** [#22](https://github.com/jt-mchorse/embedding-model-shootout/pull/22).

Sixth of twelve repos to ship the active-decision-range upper-bound axis on its architecture-doc lock (sister to `llm-eval-harness` PR #32 earlier today + four repos this week). Today's `docs/architecture.md` cites D-002…D-008 in full, so the new test passes as a posture lock on first run with no drift to backfill — fast follow-on, hours not days. Tamper-verified three axes (D-099 in MEMORY, D-002 → D-XXX in doc, MIN constant flip).

**Why this work, this session:** Second issue in today's multi-issue loop after llm-eval-harness PR #32. The pattern was missing in 8 of 12 arch-doc tests; this is fast extension work where the doc already happens to be in compliance.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Apply same pattern to `vector-search-at-scale`, `prompt-regression-suite`, `agent-orchestration-platform` in the same loop.

## 2026-05-24 — Issue #23: `sweep aggregate --format markdown|json`

**Duration:** ~20 min. **Issue:** [#23](https://github.com/jt-mchorse/embedding-model-shootout/issues/23). **Branch:** `session/2026-05-24-0337-issue-23`.

`emb-shootout sweep aggregate` only emitted a markdown table. CI consumers that wanted to assert `recall@5 >= 0.7` for a specific provider had to parse the markdown — the per-provider `results/*.json` files exist, but there was no aggregated cross-provider view that matched the markdown columns.

Added an `aggregate_json()` helper mirroring `aggregate_markdown`'s column set: returns `{"results": [<row>...], "ks": [...]}`, rows sorted by `embedder_name` so the JSON order matches the markdown table row-by-row (downstream consumers can diff the two formats). Extracted the ks-union derivation into a shared `_aggregate_ks` helper so both renderers can't drift apart. CLI gains `--format markdown|json` with markdown as the default — existing CI, the README snapshot test, and the committed `docs/benchmarks.md` workflow are all untouched.

Four new tests cover JSON shape + per-row keys, the markdown-matching row order, the union-not-intersection `ks` derivation across mismatched provider runs, and a regression guard that `aggregate_markdown`'s output bytes are unchanged after the ks helper extraction.

**Why this work, this session:** Fifth issue in the night-session multi-issue loop. The pattern repeats — every repo had at least one CLI parity gap that surfaced from reading the dispatch surface against the README claims.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue to build-sequence #6 (`chunking-strategies-lab`).

## 2026-05-24 — Issue #25: `sweep run` accepts `--out` as alias for `--output`

**Duration:** ~15 min. **Issue:** [#25](https://github.com/jt-mchorse/embedding-model-shootout/issues/25). **Branch:** `session/2026-05-24-1532-issue-25`.

`emb-shootout sweep run` was the last path-emitting subcommand in this CLI to use the older `--output` name while `corpus build`, `sweep aggregate`, and `sweep plot --out-png` / `--out-svg` all use `--out`. The asymmetry surfaced every time someone scripted the sweep — `--out` from muscle memory tripped the required-arg guard with `error: the following arguments are required: --output`. After this PR the cookbook's `--out` convention is uniform across every subcommand.

argparse's `add_argument("--out", "--output", ..., dest="output", required=True)` shape makes the fix purely additive — both flag names bind to the same `args.output` destination, so `_cmd_sweep_run`'s body is unchanged and the existing CI / Makefile / shell scripts that already pass `--output` keep working. `--output` is not deprecated, only joined.

Three new tests in `tests/test_cli_sweep_run_out_alias.py`: `--out PATH` happy path producing the documented `RunResult` shape with parent dirs auto-created; `--output PATH` regression-pin so the existing callers stay green; neither-supplied exits 2 under argparse's required-arg machinery. argparse renders the error message as `--out/--output`, the cleanest possible signal to the user that both spellings are accepted.

**Why this work, this session:** Fourth Phase B+C target of a 180-min day session. The earlier targets (`llm-eval-harness` #37, `prompt-regression-suite` #32, `mcp-server-cookbook` #31) were each closing a half-implemented capability — feature parity or observability surface. This one is naming parity: the same flag should mean the same thing across every subcommand of the same CLI.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the day-session loop. Strong candidates: `python-async-llm-pipelines` (#26's `timeout` kwarg landed but `__init__.py` docstring may still list pre-#26 signature); `chunking-strategies-lab` (run_matrix.py recently got `--strategy` filter — neighbors might have similar gaps); `agent-orchestration-platform` (recent retry-cap work; `withRetry` callback semantics could use a doc pin). 

## 2026-05-24 — Issue #27: run_sweep rejects non-positive k in k_values (full set in one pass)
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-27`

- `run_sweep` validated that `k_values` was non-empty but didn't check each element. Non-positive `k` passed through `retrieved_ids[:k]` slicing without raising: `k=0` produced a tautological `recall@0=0` baked into the output, and `k<0` silently miscounted via "all but the last N" semantics. **The wrong number, not an absent number.**
- Added a per-element guard that collects every offender in one pass, raises `ValueError(f"every k in k_values must be positive; got {sorted(bad_k)}")`. Operators see the full set of bad values in canonical sorted form so they can copy-paste the fix instead of running N rounds of fix-and-retry. `retrieve_top_k` and `ndcg_at_k` keep their own guards (each is also part of the public surface).
- Six new tests in `tests/test_sweep.py` under a `#27` block: zero raises with `[0]`; negative raises with `[-1]`; mixed `(-3, 0, 5)` lists both bad values as `[-3, 0]` in the message (lints clean with the proper `match=` arg); parametrized positive acceptance over `(1,), (5, 10), (1, 5, 10, 20)` runs cleanly and produces `recall_at_k` keys exactly equal to the input set.

**Why this work, this session:** `retrieve_top_k` and `ndcg_at_k` already raised on non-positive `k` — `k_values` was the one inlet flowing through to a permissive slicing operation. Sister to today's `rag-production-kit` #34 (Retriever k_rrf at construction), `llm-cost-optimizer` #32 (signal-name uniqueness), `llm-eval-harness` #38 (threshold_drop), `prompt-regression-suite` #33 (exception contract). Five repos in a row, same family — "the rest of the surface enforces this; one corner doesn't."

**Open questions / blockers:** none — PR ready for review.

**Next session:** Fifth iteration of today's day-session; within 15-min cleanup buffer of the 180-min cap. Stop after this iteration's PR and write the final report.

## 2026-05-25 — Issue #29: SweepResult validates cost and count fields in __post_init__
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-29`

- `SweepResult` at `emb_shootout/sweep.py:58` is a frozen dataclass with `cost_per_million_tokens: float`, `embedder_dim: int`, `n_corpus: int`, `n_queries: int`. No constructor validation. The cost field is the **load-bearing x-axis of the Pareto frontier** at `pareto.py:33-34` — a `SweepResult(cost_per_million_tokens=-1.0, ...)` silently dominates every other point on the frontier, in `docs/pareto.png`, and in the `aggregate_markdown` table's `$` column.
- Added `__post_init__` raising `ValueError(f"{field} ...")` for: `cost_per_million_tokens < 0.0`, `embedder_dim < 1`, `n_corpus < 0`, `n_queries < 0`. Centralized at `SweepResult` (not at the five providers) so user-BYO Embedder protocol implementers benefit automatically without copying the validation per provider. All three construction paths protected: `run_sweep` (production), `from_dict` (deserialization round-trip), direct test fixtures.
- Nine new collected cases in `tests/test_sweep.py` under a `#29` block: parametrized over 3 negative-cost values; parametrized over 4 (count-field × bad-value) combos covering `embedder_dim < 1`, `n_corpus < 0`, `n_queries < 0`; one inclusive-zero acceptance test; one round-trip-corrupt-JSON test that pins `from_dict` raises on tampered cost. `_valid_sweep_result_kwargs()` test helper centralizes the fixture so each negative test only mutates the field under test. Full suite 124/124 (was 115 after #27/#28).

**Why this work, this session:** Mirror of today's `llm-cost-optimizer` PR #35 (`ModelPricing.__post_init__`) and `rag-production-kit` PR #37 (`ModelPrice.__post_init__`). The three cost-aware repos in the portfolio now defend their dashboards consistently against sign-corrupting values. D-006 anchors the contract — operator-supplied cost — extended from "no missing" to "no sign-corrupting".

**Open questions / blockers:** none — PR ready for review.

**Next session:** Fourth Phase B+C target of today's day session after `llm-eval-harness` #40, `llm-cost-optimizer` #34, `rag-production-kit` #36. Time remaining in the 180-min cap permits one more if a viable target surfaces in the remaining repos. Build sequence #6 (`chunking-strategies-lab`) is the natural next pickup.

## 2026-05-25 — Issue #31: SweepResult finiteness + integer guards
**Duration:** ~25 min · **Branch:** `session/2026-05-24-issue-31`

- Four sign-only checks let `NaN`/`+Infinity`/non-int through. `SweepResult.cost_per_million_tokens` accepted NaN which propagated into the Pareto frontier comparator at `pareto.py:33-34` where every NaN comparison is false → dominance check silently degrades. The three count fields (`embedder_dim`, `n_corpus`, `n_queries`) were typed `int` but accepted float/NaN at runtime — NaN dim makes `len(vec) == dim` always false; fractional dim truncates silently. `ndcg_at_k(k)` and `retrieve_top_k(k)` sign-only `<=0` accepted NaN (cryptic TypeError deep inside slicing) and fractional k (silent truncation).
- Tightened `cost_per_million_tokens` to `math.isfinite + >= 0.0`. Tightened the three count fields to `isinstance(int)` (bool excluded explicitly since Python's bool subclasses int) + existing comparison. Tightened both math helpers `k` to `isinstance(int) + positive`. Existing tests with loose `"positive"` / `"must be"` matchers unchanged; three tests pinning the exact old message updated.
- 12 new parametrized tests in `tests/test_sweep.py` under a `#31` block: rejection per field over `[NaN, +Infinity, -Infinity]` for cost; `[1.5, NaN, True, fractional]` for int fields; `[1.5, NaN, True, str]` for math helpers. Test count 148.

**Why this work, this session:** Ninth (and final) Phase B+C target in the 360-min night session. Second PR in embedding-model-shootout tonight; the first was via the Phase A fixup-merge of #30 (sign-only `__post_init__` shipped in #29). The two together close the silent-zero → silent-negative → silent-NaN/Infinity arc on `SweepResult` and on the math helpers it depends on.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop across remaining unvisited-tonight-for-second-iteration repos: `chunking-strategies-lab`, `vector-search-at-scale`, `python-async-llm-pipelines`. Each had a fixup-merge today but no Phase B+C finiteness sweep yet.

## 2026-05-25 — Issue #33: provider batch_size sign-only sweep + hoist before lazy import
**Duration:** ~25 min · **Branch:** `session/2026-05-25-1620-issue-33`

- Five lazy-loaded API provider classes (CohereProvider, VoyageProvider, OpenAIProvider, BGEProvider, NomicProvider) shared the identical sign-only `batch_size <= 0` check. All five tightened to the portfolio-wide `isinstance(int) + reject bool + positive` pattern. Two failure modes closed: `Provider(batch_size=True)` constructed cleanly and embedded one item at a time, inflating API call count and cost telemetry; `Provider(batch_size=0.5)` constructed cleanly and crashed inside `range(0, len(items), self.batch_size)` with a far-from-the-call-site `TypeError`.
- Structural change worth noting: validation is now hoisted ABOVE the lazy `import <provider-sdk>` block in each `__init__`. This makes the contract testable in CI without `cohere`, `voyageai`, `openai`, or `sentence-transformers` installed AND fail-fast on misconfig before slow client init. The behavior change is benign — bad input still raises; the error type just becomes `ValueError` (preferred) instead of `ImportError` (when extras missing) or post-client-init `ValueError` (when extras installed).
- New test file `tests/test_provider_batch_size_validation.py` runs a 5 × 10 parametrize matrix (5 providers × 10 bad values) across all five classes with no provider extras installed; +50 net tests (142 → 192). Ruff clean.

**Why this work, this session:** Fourth Phase B+C target in the 180-min day session. After mcp-cookbook README drift, llm-cost-optimizer batch __post_init__, and rag-production-kit retrieval-fusion sweep, embedding-model-shootout's 5-provider uniform pattern was a clean, well-scoped finisher. The hoist-before-lazy-import insight transfers to other repos with lazy-import constructors — file follow-up issues if relevant.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Pattern is now at three repos today (cost batch, rag retrieval, emb providers). If the trending workflow surfaces fresh topics, switch. Otherwise consider `chunking-strategies-lab` strategies sweep (chunk_chars/overlap_chars/max_chunk_chars across 5 strategy classes — same uniform shape as this PR).

## 2026-05-26 — Issue #35: Close #34's deferred validation gaps (hash embedder + query gen)
**Duration:** ~25 min · **Branch:** `session/2026-05-25-1800-issue-35`

- `HashEmbedderProvider.dim` and `.ngram`: replaced sign-only checks with the portfolio positive-int contract. `dim=True` no longer silently produces a 1-element name-tagged provider; `dim=128.0` no longer surfaces as `TypeError: can't multiply sequence by non-int` deep inside `_embed_one`.
- `build_queries.n`, `.min_words`, `.max_words`: each parameter now checked independently with the positive-int contract so the error message names the offending field; the paired `max_words >= min_words` invariant runs after both type contracts.
- 71 new parametrize tests. Pre-existing `test_build_queries_validates_inputs` updated to the new message shape (`"n must be a positive integer"`). `test_hash_provider_validates_dim` used loose `match="dim"` and still passes unchanged. Full suite 192 → 263. Ruff clean.

**Why this work, this session:** Third Phase B+C target in today's 180-min DAY session. PR #34 explicitly listed these five sites as the "Out of scope (file separately if needed)" follow-ups. Closing them keeps the contract uniform across all construction sites in the repo and finishes the portfolio-wide closure of named deferred-lists for the day.

**Open questions / blockers:** PR ready for review. Note for documentation: #34's body called the function `synthesize_queries`; the actual name in `emb_shootout/queries.py` is `build_queries` — issue body documents the rename so future readers can grep both names.

**Next session:** With the three explicit deferred-lists closed (`llm-eval-harness#45`, `rag-production-kit#43`, `embedding-model-shootout#36`), the next natural target is a survey-driven discovery pass on the remaining repos for boundary-validation gaps that match the same shape.

## 2026-05-26 — Issue #37: Add `emb_shootout/io_utils.atomic_write_text`, route cli / corpus / notebook writes through it
**Duration:** ~30 min · **Branch:** `session/2026-05-26-1930-issue-37`

- The 2026-05-26 morning atomic-write arc shipped helpers across six portfolio repos (rag-production-kit, llm-eval-harness, llm-cost-optimizer, prompt-regression-suite, mcp-server-cookbook, ai-app-integration-tests). This repo wasn't part of that pass and had four production write sites still using `Path.write_text` or the streaming `open("w") + f.write()` shape, both non-atomic.
- The four routed sites: `cli.py:_cmd_sweep_run` (per-provider result JSON written under `results/` and consumed by both aggregator and plot per D-007); `cli.py:_cmd_sweep_aggregate` (renders the markdown that the README's "Benchmarks" section is built from); `corpus.py::write_jsonl` (the corpus that every sweep reads — row-oriented, so a truncation at a row boundary passes the parser silently and quality numbers drift down without a loud signal); and `notebooks/_build_notebook.py:main` (the reproduce notebook). The corpus helper changed shape from streaming-write to build-string-in-memory-then-atomic-write; D-002 bounds corpus size at one chunk per stdlib member, on the order of a few thousand rows — fits in memory comfortably, and the streaming shape's only upside was memory amortization at scales the spec doesn't reach.
- D-009 codifies the package-level `io_utils` pattern for this repo, matching `rag_kit/io_utils.atomic_write_text` (rag-production-kit#44/#45) and `eval_harness/io_utils.atomic_write_text` (llm-eval-harness#51, D-015). Tests: 6 unit tests on the helper (happy path, parent-dir create, overwrite, three load-bearing failure invariants — destination-absent on rename failure, no leftover `.tmp` siblings, pre-existing-file-unchanged on overwrite failure) and 4 per-call-site integration tests proving each routes through the helper. The corpus write test pins the new load-bearing invariant the prior `open("w")` shape could never offer: a corpus re-build that fails mid-write leaves the prior corpus intact so subsequent sweeps aren't silently degraded. Full suite 263 → 273. Lint/format green.

**Why this work, this session:** Second Phase B target of today's 180-min DAY session, after Phase A merged six atomic-write PRs and Phase B's first issue (llm-eval-harness#50) promoted that repo's helper to module level. This repo had the most non-atomic write sites of the five repos NOT in the morning arc (others have zero or one). Closing it brings portfolio atomic-write coverage to 7 of 12 repos. The other four candidates (`agent-orchestration-platform`, `nextjs-streaming-ai-patterns`, `python-async-llm-pipelines`, `chunking-strategies-lab`, `vector-search-at-scale`) need a similar scan; `agent-orchestration-platform` already known to have two non-atomic `fs.writeFile` sites (TypeScript pattern, separate PR shape).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the multi-issue loop. Plausible next targets: (a) `agent-orchestration-platform` (TypeScript parallel of this PR — `src/bin/eval-runner.ts:72` `fs.writeFile` for eval output, `scripts/render-eval-snapshot.ts:25` for markdown render), (b) scan the remaining four repos for atomic-write gaps and close any found, (c) pivot to a different harm class entirely (input-trust on external API responses, resource leaks on error paths, test-determinism guarantees).

## 2026-05-26 — Issue #39: README decision-range upper-bound lock
**Duration:** ~7 min · **Branch:** `session/2026-05-26-2328-issue-39`

- Added `tests/test_readme_decision_range.py`.
- Added `D-002…D-009` citation in `## Why these decisions`.

**Why this work, this session:** Propagation 5 of 10 of the cross-portfolio drift class authored in chunking-strategies-lab.

**Open questions / blockers:** none.

**Next session:** Continue propagation to vector-search-at-scale.

## 2026-05-27 — Issue #41: drop stale "· this PR" from sweep-harness header + banned-phrase lock
**Duration:** ~10 min · **Branch:** `session/2026-05-27-0328-issue-41`

- `README.md:163` carried PR-time framing ("· this PR") for the sweep harness — the repo's primary shipped surface, not a PR in flight. Same drift class `prompt-regression-suite#43` and `llm-cost-optimizer#46` just resolved.
- Rewrote the header to steady-state form.
- New lock: `tests/test_readme_banned_phrases.py` with `BANNED_PHRASES = ("this pr",)` + hard-pin tuple test. Mirrors the lock from `prompt-regression-suite#43`.
- Smallest diff in the propagation arc so far (only one stale header here vs. four in the prior two repos), but the lock is identical and future-protects.

**Why this work, this session:** Iteration 5 of an autonomous NIGHT session, third repo in the README banned-phrase lock propagation arc.

**Open questions / blockers:** none — PR ready for review.

**Next session:** `python-async-llm-pipelines` (2 hits) is the last known repo with this drift; loop continues.

## 2026-05-27 — Issue #43: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **PR:** #44

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-06-01 — Issue #45: Corpus-JSONL collecting-mode validator
**Duration:** ~13 min · **Branch:** `session/2026-06-01-2311-issue-45`

- Shipped `emb_shootout.validate.validate_corpus(path)` — walks a corpus JSONL in collecting mode and returns a frozen `ValidationReport` with `n_rows`, `n_valid`, and a tuple of findings, each `(line_no, reason, code)`. Ten finding codes cover `json.loads` failures (`malformed_json`, `not_an_object`), schema gaps (`missing_chunk_id`, `missing_text`, `non_string_*`, `empty_*`), uniqueness (`duplicate_chunk_id`), and the empty-file case. Blank lines silently skipped so `validate` and `_read_corpus_jsonl` agree on row counts.
- Wired `emb-shootout corpus validate <path> [--json]` into `cli.py`. Exit codes 0 clean / 1 findings / 2 I/O error — same as `eval-harness validate` and `prompt-snap validate` so consumers can chain validators uniformly.
- Coverage: `tests/test_validate.py` is 21 cases — happy path, accumulating-errors (does not fail fast), one parametrized positive per finding code, duplicate detection (shadowed row not counted as valid), blank-line silent-skip, empty-file `empty` finding, `FileNotFoundError`, `to_dict` JSON shape, `frozen=True` dataclass shape lock, and three CLI end-to-end cases.
- README "What this is" gains a fifth bullet and `[#45]` reference link. `docs/architecture.md` gains a `validate` module bullet and `corpus validate` to the CLI subcommand list with `(#45)` on each; `tests/test_architecture_doc.py` `KNOWN_SHIPPED_ISSUES` and its hard-pin tuple extended to include `#45`.
- Live-tested against the real `data/corpus.jsonl` (12,010 CPython stdlib rows): exit 0 in one pass with `ok: ... rows=12010 valid=12010 findings=0`. Confirms no false positives on a healthy corpus. Full suite 298 / 298 pass, ruff clean.

**Why this work, this session:** First iteration of a multi-issue day-session. Phase A merged four observability-parity PRs (one each in eval-harness, prompt-regression-suite, cost-optimizer, rag-kit) leaving every portfolio repo with zero open issues. The pattern that just shipped in two of those repos — collecting-mode validate as a pre-flight before fail-fast input readers — generalized cleanly to emb-shootout's `_read_corpus_jsonl`. Filed the issue, posted the plan, then shipped.

**Open questions / blockers:** None — ready for review. Result-JSON validate (`sweep validate-results`) is a low-priority follow-up only if the pattern proves out further.

**Next session:** Continue the day-session loop on another repo that hasn't been touched since 2026-05-27. `chunking-strategies-lab` is next in build-sequence order among the still-untouched repos and is the natural home for the next iteration.

## 2026-06-02 — Issue #47: Chunk.to_dict + explicit SweepResult.to_dict
**Duration:** ~18 min · **Branch:** `session/2026-06-02-0410-issue-47`

- Closed the last two `dataclasses.asdict` usages in this repo:
  - `emb_shootout/sweep.py`: `SweepResult.to_dict` was using `asdict(self)` with a `recall_at_k` post-processing step. Rewrote explicit field-by-field (9-field contract). Preserves the int→str transformation for `recall_at_k` keys (JSON has no integer key type). `notes` is shallow-copied so caller mutation doesn't bleed back into the frozen dataclass. `asdict` import dropped.
  - `emb_shootout/corpus.py`: `Chunk` had no `to_dict` at all; the load-bearing `chunks.jsonl` artifact was shaped by raw `asdict(chunk)`. Added `Chunk.to_dict` (6-field contract); replaced the asdict call site in `_write_corpus_jsonl`. `asdict` import dropped.
- 7 new tests: 4 in `test_sweep.py` (sorted-keys pin, `recall_at_k` key stringification, `from_dict` round-trip regression to confirm the explicit shape parses identically, notes list-copy guard) + 3 in `test_corpus.py` (Chunk sorted-keys pin, value round-trip, **`_write_corpus_jsonl` shape acceptance regression** asserting every JSONL row has the 6-field set). Full suite 298 → 305 pass. Ruff check + format clean.
- `grep -rn asdict emb_shootout/ scripts/` returns only documentation references (the inline comments describing the prior shape). No source-level asdict serialization remains.

**Why this work, this session:** Iteration 8 of the night session loop. Audit of recently-touched Python repos surfaced `embedding-model-shootout` as the last one in the observability-parity arc with remaining `asdict` reliance. Closing both surfaces completes the arc at six Python repos.

**Open questions / blockers:** none — ready for review.

**Next session:** Portfolio observability-parity arc is now fully saturated across all Python JSON-emitting repos at both package and script levels. Future iterations should pivot to either operator-blocked items or novel parity opportunities outside the asdict / to_dict arc.

## 2026-06-17 — Issue #49: Workflow YAML-parseability lock
**Duration:** ~8 min · **Branch:** `session/2026-06-17-1922-issue-49`

Added `tests/test_workflows_yaml_parseable.py` (3 tests for `ci.yml`)
and pulled `pyyaml>=6.0` into `dev` extras.

**Why this work, this session:** Seventh hop of the `portfolio-ops#30`
propagation arc.

**Open questions / blockers:** none — PR #50 open.

**Next session:** continue propagation to the remaining 5 repos.

## 2026-06-18 — Issue #51: timeout-minutes guard + lock test
**Duration:** ~15 min · **Branch:** `session/2026-06-18-0324-issue-51`

- Added `timeout-minutes: 15` to every job in `ci.yml` (`lint`, `test`, `memory-check`).
- Added `tests/test_workflows_timeout_minutes.py` — 10 new tests (1 smoke + 3 jobs × 3 parametrized invariants).

**Why this work, this session:** part of the portfolio-wide propagation of the timeout-minutes silent-rot lock. `llm-eval-harness` PR #63 shipped first; this is the fifth propagation hop. The portfolio-ops audit (#36) surfaces every unprotected repo weekly; this PR drops `embedding-model-shootout` from its findings.

**Open questions / blockers:** none. Full pytest + ruff clean.

**Next session:** continue propagation to the remaining 6 unprotected repos.

## 2026-06-18 — Issue #53: concurrency guard + lock test
**Duration:** ~8 min · **Branch:** `session/2026-06-18-1529-issue-53`

- Added top-level `concurrency:` to `ci.yml`.
- Copied lock test from llm-eval-harness; docstring origin updated.

**Why this work, this session:** seventh per-repo hop in the
concurrency-lock arc.

**Open questions / blockers:** none. Test count 315 → 322.

**Next session:** continue propagation to remaining 5 repos.

## 2026-06-19 — Issue #55: emb-shootout corpus validate --out (close arc)
**Duration:** ~22 min · **Branch:** `session/2026-06-19-0330-issue-55`

- Added `--out PATH` to `emb-shootout corpus validate` (the last hop
  in the four-repo validate-CLI sink-parity propagation arc).
- `_cmd_corpus_validate` builds the rendered string once, routes
  through `emb_shootout/io_utils.atomic_write_text` when `--out` is
  set, else `sys.stdout.write(rendered)`. Findings continue to print
  to stderr in human-readable mode regardless of `--out`.
- 6 new tests; README unchanged.

**Why this work, this session:** closing the arc. After this PR, all
four Python validate CLIs in the portfolio share one shape — one
atomic-write helper per repo, one operator workflow, one stderr
findings contract.

**Open questions / blockers:** none. 322 → 328 pytest passes. PR #56
open and ready.

**Next session:** consider extending the validate-CLI shape to a
`--format` choice covering text/json/sarif so CI workflows can route
shape uniformly across repos. Or close additional sibling propagation
gaps that surfaced (e.g., bench-script `--out` in rag-production-kit).

## 2026-06-22 — Issue #57: run_sweep — reject duplicate k_values
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1916-issue-57`

- Found via a Phase A Explore-subagent sweep over the core package (sweep/pareto/corpus/queries/io_utils/validate/providers) — the only real bug in an otherwise-saturated repo, picked because emb-shootout was the staleest (>36h) at build-sequence position 5. `run_sweep`'s per-query loop iterates `k_values` directly and increments `hits_at_k[k]` once per occurrence, while `hits_at_k` and the output `recall_at_k` dict carry one entry per *distinct* k. So a k appearing N times counted each hit N times: `k_values=(5, 5)` produced `recall@5 = 2.0` — a mathematically invalid number from a benchmark whose whole job is trustworthy retrieval scores.
- This is the sibling gap of the `#27` per-element k guard: `#27` rejects non-positive k fail-loud, but every `#27` test uses distinct k values, so the duplicate case fell through. Fix extends that same block to reject duplicates one-pass (every duplicated value surfaced once, sorted; non-duplicates omitted). Chose reject over silent de-dupe to match the adjacent fail-loud philosophy — a duplicate k in a sweep signals an operator mistake, and the result dict is keyed by k so a duplicate carries no distinct meaning.
- 3 new tests (rejection, all-dupes-in-one-message, and a pin that the duplicate form never reaches the corrupt computation). Verified all 3 fail pre-fix. Suite 328 → 331, ruff clean. PR #58 ready.

**Why this work, this session:** the repo had zero open issues; rather than a synthetic README fill, a dogfood sweep surfaced a real silent-corruption bug in the headline metric — strictly higher value.

**Open questions / blockers:** none.

**Next session:** the k_values guard is now complete on both the non-positive (#27) and duplicate (#57) axes. No specific lead remains in `sweep.py`; pareto/corpus/queries scanned clean this session.

## 2026-06-23 — Issue #59: validate_corpus skipped the duplicate-chunk_id check on field-error rows
**Duration:** ~20 min · **Branch:** `session/2026-06-23-1940-issue-59`

- After fixing the same bug in `chunking-strategies-lab` (#60), a cross-repo propagation check found the shared collecting-mode validate pattern carried the bug here too: `validate_corpus` early-`continue`d on any field finding before the duplicate-chunk_id check, so a row that was both a duplicate and field-invalid reported only the field error, and the duplicated chunk_id was never recorded.
- Mirrored the chunking fix: run the dup check independently, guarded on a valid `chunk_id`, register valid chunk_ids even on field-invalid rows, count `n_valid` only for fully-clean rows. Also audited `prompt-regression-suite`'s validator and confirmed it is not affected (its continue is structurally forced when the snapshot fails to load). Suite 331 → 333, ruff clean.

**Why this work, this session:** fifth dogfood find of the DAY session, and the highest-leverage kind — a real silent-rot instance that had propagated across sibling repos with a shared pattern.

**Open questions / blockers:** none.

**Next session:** none specific to this issue.

---
## 2026-06-24 — Issue #61: SweepResult didn't validate recall@k / nDCG@10 values
**Duration:** ~25 min · **Branch:** `session/2026-06-24-0407-issue-61`

- `SweepResult.__post_init__` guarded cost (finite/≥0, #31), `embedder_dim`, and the counts — but not the metric values. recall@k and nDCG@10 are [0,1] proportions, yet a corrupt/hand-edited result (loaded via `from_dict`) with recall=1.5 or NaN was accepted, silently winning the Pareto dominance comparison and rendering nonsensical plot points.
- Validated each `recall_at_k` value and `ndcg_at_10` are finite and in [0,1] with a descriptive ValueError, covering both direct construction and the `from_dict` read path. Same loader value-validation class as chunking #62.
- 16 new tests (parametrized out-of-range/non-finite recall + ndcg, inclusive boundaries, from_dict tampered recall). Red via `git stash`, green after. Suite 333 → 349, ruff clean.

**Why this work, this session:** embedding-model-shootout was next non-tier in build sequence; sweep/validate/corpus were saturated, so a dogfood sweep of the Pareto/metric path surfaced this asymmetry in the existing `__post_init__` guard chain.

**Open questions / blockers:** none.

**Next session:** pareto.py / plot.py / the provider modules remain the dogfood frontier; `embed_latency_ms` value validation is a small deferred follow-up.

---
## 2026-06-25 — Issue #63: reject a non-finite embedder vector in run_sweep
**Duration:** ~18 min · **Branch:** `session/2026-06-25-2342-issue-63`

- `run_sweep` checked the embedder's output length but not component finiteness. A single `NaN`/`Inf` component makes `cosine()` return `NaN`, whose all-False comparisons scramble `retrieve_top_k`'s sort — yet `recall = hits/n_queries` and the averaged NDCG stay finite and in `[0,1]`, so the `SweepResult` guard (#62) can't catch it and the benchmark reports plausible-but-wrong numbers.
- Fix: a `_reject_non_finite_vectors` guard at the embedder-output seam (beside the existing length check), for both corpus and query vectors, naming the offending vector + dim. The hot `cosine` path is left untouched so latency numbers are unaffected — the agent-proposed in-cosine guard would have taxed the very latencies the tool measures. Mirrors prompt-regression's `NonFiniteEmbeddingError` seam. Five tests; red-green verified (without the guard all four corrupt cases produced a finished `SweepResult`). Suite 349 → 354, ruff clean.

**Why this work, this session:** fourth and final issue of a multi-issue DAY session. With the priority-tier real bugs exhausted, a strict defensive-gap sweep across the research/perf repos surfaced this — the established non-finite hardening arc (#29/#31/#61/#62) guarded the *metrics* but not the embedder's raw output vectors.

**Open questions / blockers:** none.

**Next session:** the non-finite hardening arc now covers comparator inputs through to output metrics; `embed`-latency finiteness was considered and deferred (different domain — latency, not a [0,1] rate).

## 2026-06-27 — Issue #67: build_queries snippets weren't verbatim substrings
**Duration:** ~25 min · **Branch:** `session/2026-06-27-0327-issue-67`

- `build_queries` tokenized each chunk with `\S+` (dropping whitespace) and rebuilt the snippet via `" ".join(...)`, collapsing newlines/tabs/multi-space gaps to single spaces. The real corpus is `"{signature}\n\n{docstring}"` — full of newlines — so **173/200** generated queries were *not* substrings of their source chunk, breaking the module's documented "verbatim contiguous-word snippet → perfect retriever returns that chunk first" contract. The existing `test_build_queries_assigns_expected_chunk_id_correctly` passed only because its `_CORPUS` fixtures are single-line single-space strings.
- Fixed by capturing each word's `(start, end)` char span via `_WORD_RE.finditer` and slicing the source verbatim (`chunk.text[spans[start][0] : spans[start+window-1][1]]`). The RNG call sequence is identical (`len(spans) == len(words)`), so determinism and the window-length distribution are unchanged — only the snippet *text* is now verbatim. Post-fix: 200/200 verbatim. Added a regression test using realistic multi-line chunks. Suite 361 → 362, ruff clean; benchmark snapshot unaffected (hash embedder collapses whitespace identically).

**Why this work, this session:** third issue of a multi-issue NIGHT run, surfaced by a parallel dogfood agent with a deterministic 173/200-violation repro on the real corpus.

**Open questions / blockers:** none.

**Next session:** the verbatim contract now holds for whitespace-sensitive (real-provider) embedders; the single-line `_CORPUS` fixture remains but the new multi-line test is the targeted guard.

## 2026-06-28 — Issue #69: Pareto plot highlighted dominated points by name collision
**Duration:** ~25 min · **Branch:** `session/2026-06-28-1604-issue-69`

- `render_pareto` chose each scatter point's color by matching the *string* `embedder_name` against the frontier's names. When two distinct `SweepResult`s share a provider name — realistic per D-007 (one file per run, so running the same provider twice yields two same-named results, one Pareto-dominated) — the dominated point was painted in the frontier highlight color (`#d62728`) instead of muted (`#7f7f7f`). The chart then visually asserts a dominated configuration is on the frontier — the exact wrong comparison the plot exists to communicate. The connecting polyline was already frontier-object-based, so only the per-point coloring was wrong.
- Fixed by matching on object identity (`frontier_ids = {id(r) for r in frontier}`; `if id(r) in frontier_ids:`); `pareto_frontier` returns the actual input objects, so identity is exact. Added a regression test that intercepts `_import_matplotlib` with a small recording-stub `plt` and asserts the dominated same-named point is muted — no SVG parsing, no display. Proven to fail pre-fix; suite 362 → 363, ruff clean.

**Why this work, this session:** fourth substantive issue of a multi-issue DAY run, and the second real bug found by dogfood after three consecutive clean passes (rag-production-kit, python-async-llm-pipelines, vector-search-at-scale) — a genuine correctness defect in what the chart visually claims, not a cosmetic nit.

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-29 — Issue #71: architecture.md named a nonexistent function (compute_frontier)
**Duration:** ~18 min · **Branch:** `session/2026-06-29-0342-arch-doc-drift`

- `docs/architecture.md` named `emb_shootout.pareto.compute_frontier()` (Mermaid node + bullet), but no such symbol exists — the real, tested function is `pareto_frontier` (the README already uses it, locked by `test_public_surface`). The same doc also documented `run_sweep(provider, corpus, queries)` while the real signature is `run_sweep(corpus, queries, *, embedder)`.
- Fixed both references and added `test_dotted_symbol_refs_resolve`, which imports each `emb_shootout.<module>` referenced in the doc and asserts the symbol exists — closing the drift class the existing slash-path-only check missed (verified it fails on the old name, passes on the fix).

**Why this work, this session:** fifth issue of the night run. A parallel audit subagent swept this repo, found no logic bug (mature, 363 tests, Pareto/metric code correct), and surfaced this dotted-symbol doc drift — same class as python-async #68 and rag-production-kit #100.

**Open questions / blockers:** none.

**Next session:** dotted `emb_shootout.module.symbol` references in architecture.md are now lock-tested against the real package surface.

## 2026-06-30 — Issue #73: retrieve_top_k broke cosine ties by corpus order, making recall@k non-deterministic
**Duration:** ~20 min · **Branch:** `session/2026-06-30-1555-issue-73`

- `retrieve_top_k` (`sweep.py:271`) sorted by similarity with `reverse=True`; Python's stable sort left tied cosine similarities in corpus-read order, so recall@k / NDCG at a top-k boundary depended on how the corpus was passed in — not the (similarity, chunk) set. Verified firsthand: the same query + embedder + corpus *set*, reordered, gave recall@1 of 1.0 vs 0.0.
- Fixed by sorting on `(-similarity, chunk_id)` so the ranking is a pure function of the data; similarities are guaranteed finite upstream so negation is safe. Same determinism class as chunking-strategies-lab #68 and this repo's #69. +3 tests (retrieve invariance, run_sweep invariance — the end-to-end repro, fails pre-fix — and a non-tied over-rejection guard). Suite 364 → 367, ruff clean.

**Why this work, this session:** sixth issue of a DAY multi-issue run, second non-tier repo (after prompt-regression-suite #93), per build sequence. Zero open issues → dogfood-and-file: I reviewed pareto/sweep/io_utils myself (found this in sweep.py) while an Explore hunter scanned cli/corpus/queries/validate/plot/providers — it surfaced a cluster of four cli.py exit-code-contract gaps, filed as **#75** for a future session.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop; #75 (cli.py exit-2 cluster) is a clean follow-up.

## 2026-06-30 — Issue #75: CLI seams leaked raw tracebacks (exit 1) instead of exit 2
**Duration:** ~30 min · **Branch:** `session/2026-06-30-1946-issue-75`

- Three `cli.py` seams broke the `0=clean / 1=findings / 2=I/O|usage` exit contract by leaking raw tracebacks at exit 1: (1) `_read_corpus_jsonl` (the sweep-run path, which skips `validate_corpus`) raised `KeyError`/`JSONDecodeError` on a malformed row; (2) `_cmd_sweep_aggregate` raised `JSONDecodeError` on a truncated result file; (3) `atomic_write_text` to an unwritable `--out` in `_cmd_corpus_validate` and `_cmd_sweep_aggregate` raised `OSError`. Fixed each → clean `error:` on stderr + exit 2: `_read_corpus_jsonl` now raises a `path:lineno`-tagged `ValueError` that `_cmd_sweep_run` catches; aggregate catches per-file decode/OS errors naming the bad file; both write sites catch `OSError`.
- +6 lock tests (the 5 exit-2 cases fail pre-fix with the raw tracebacks; unwritable-`--out` is forced hermetically by pointing `--out` at an existing directory so `os.replace` raises `IsADirectoryError`) plus a happy-path guard. Updated one pre-existing test (`test_sweep_aggregate_out_routes_through_atomic_helper`) that asserted the *old* raw-`OSError` propagation — it now asserts the exit-2 translation while still proving the write routes through `atomic_write_text` (the monkeypatched `os.replace` still fires). Suite 367 → 373, ruff clean.

**Why this work, this session:** fifth issue of a DAY multi-issue run and the first non-tier repo, after the priority tier's clean unblocked work was exhausted (D-009 rotate-to-non-tier). Picked as the highest-priority clean non-tier issue (med). Deferred `_cmd_sweep_run`'s own write guard (not in this 3-seam cluster) — noted in the PR as an adjacent parity item.

**Process note:** I started editing `cli.py` on `main` before creating the branch or posting the plan — the same code-before-plan slip flagged previously. Caught it before any commit (stashed → branched → restored → posted the plan with an honest note). Recording it so the pattern stays visible.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop.

## 2026-06-30 — Issue #77: `sweep plot` raised a raw traceback on a malformed result JSON
**Duration:** ~20 min · **Branch:** `session/2026-06-30-2345-issue-77`

- `_cmd_sweep_plot` (`cli.py:174`) parsed every result file with a bare list comprehension, so a hand-edited/truncated `*.json` in `--results-dir` raised an uncaught `JSONDecodeError` (or `OSError`) and exited 1 with a traceback. The sibling `_cmd_sweep_aggregate` was hardened in #75 to catch these per-file (name the bad file, exit 2 per the usage contract) — the plot path was missed by that sweep. Reproduced firsthand before acting. Fixed by applying the same per-file `try/except (json.JSONDecodeError, OSError)` loop; schema-shape errors stay out of scope to mirror #75 exactly.
- +2 tests: a malformed-JSON case and an unreadable-file case (a directory named `adir.json` so `read_text` raises `IsADirectoryError`). Both fire before `render_pareto`, so they are hermetic regardless of whether matplotlib is installed; both fail pre-fix. Suite 373 → 375, ruff + format clean.

**Why this work, this session:** third issue of a DAY multi-issue run (after chunking-strategies-lab #95 and llm-cost-optimizer #116). Found by dogfood bug-hunt in a saturated portfolio (no open priority:high/med code issues); this round ran parallel hunts on rag (telemetry/fusion) and embedding-model-shootout (metrics), and the emb hunt surfaced this exit-code sibling gap. Filed **#77** then fixed it in-session.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. The deferred `_cmd_sweep_run`'s own `atomic_write_text` (noted in #75) remains a separate future parity item.

## 2026-07-02 — Issue #79: escape pipes in the benchmark comparison table (~15 min)

**What got done.** `aggregate_markdown` renders the cross-provider benchmark table (written to the benchmark markdown by `sweep run`). It interpolated `embedder_name` into a GitHub-flavored table cell without escaping `|`, so a pipe in the name split the cell into extra columns and corrupted the table's alignment. `embedder_name` reaches it with a pipe via `SweepResult.from_dict` (external result files) or a BYO embedder with a config-tagged name. Escaped `|` → `\|` and added a lock test asserting the data row's unescaped-pipe count matches the header's. Verified it fails before the fix and passes after; full suite green, ruff clean.

**Why prioritized.** This was the second issue of a multi-issue DAY run. After shipping the sibling fix in llm-eval-harness (#134) and finding the four other priority-tier repos either exhaustively hardened or blocked on JT decisions, I rotated to embedding-model-shootout and found this same GFM-table pipe-escaping gap in a benchmark-output path — the same bug class as rag-kit #130 and llm-eval-harness #134.

**Open questions / blockers.** None for this issue. Note: GFM-table pipe escaping is now a confirmed recurring cross-repo class (three instances) — worth grepping other repos' markdown emitters for free-form cells interpolated without `.replace("|", ...)`.

## 2026-07-03 — Issue #81: `sweep run --queries 0`/negative leaked a raw traceback instead of `error:` + exit 2
**Duration:** ~20 min · **Branch:** `session/2026-07-03-0334-issue-cli`

- `_cmd_sweep_run` (`emb_shootout/cli.py:110`) called `build_queries`/`run_sweep` **outside** the corpus-read try/except, so a degenerate `--queries 0`/negative raised `build_queries`'s `ValueError("n must be a positive integer")` as a **raw traceback at exit 1** — violating the CLI's exit-code contract (bad input → `error:` on stderr, exit 2) that #75/#77 established on every other sweep/corpus seam. Reproduced firsthand (traceback/exit 1 → `error: ...`/exit 2).
- **Fix:** wrap the query/sweep calls in the same `except ValueError → error: + return 2` translation the sibling seams use. +2 parametrized regression tests (`--queries 0` and `-5` → exit 2, `positive integer` on stderr, no traceback, no output written). Suite 376 → 378, ruff + format clean.

**Why this work, this session:** fourth issue of a NIGHT run. After the core metric code was hunted clean (and #79 pipe-escape shipped earlier), a peripheral-focused hunt on the CLI/scripts surface surfaced this. Same operator-facing CLI-robustness class as rag-production-kit #114.

**Note (contrast):** llm-cost-optimizer's `bench_savings --n 0`/negative is an *explicitly tested and supported* empty-workload contract (exit 0), not a bug — different repos, different contracts; don't blindly port this finding.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. Portfolio deeply saturated.

## 2026-07-05 — Issue #83: align aggregate_markdown table when recall_at_k is empty (~15 min)

**What got done.** `aggregate_markdown()` spliced the per-k recall columns asymmetrically — the header used a fixed `| {header_recall} |` wrapper that always emits a cell, while the separator's `"|".join(... for _ in ks)` emitted nothing when the recall-key union was empty. A set of results whose `recall_at_k` is empty on all of them (`ks == []`) therefore produced a header (and data rows) with a phantom empty column the separator lacked: header parsed to 10 columns, separator to 9, and GitHub rendered a broken table. Fixed by building the recall columns as one segment (a trailing `|` per column) that contributes nothing to header, separator, and every data row when `ks` is empty. Byte-identical output for the non-empty case (the byte-identical snapshot test still passes). Added a regression test asserting header/separator/data-row column counts all match with no phantom `||`. Full suite green (380 passed), ruff clean. PR #84.

**Why prioritized.** Second issue of the night run, from a parallel dogfood bug-hunt across the not-yet-saturated repos. The CLI pipeline can't hit this (`k_values` validated non-empty), but `SweepResult.__post_init__` accepts `recall_at_k={}` and `from_dict` loads one from an external result file — the exact threat model the `embedder_name` pipe-escape fix (#79) already hardens. Reproduced firsthand before filing and fixing. Chose graceful rendering over rejecting empty recall in `__post_init__`, consistent with the function's existing empty-results and piped-name handling.

**Open questions / blockers.** None — ready for review.

## 2026-07-07 — Issue #85: sweep exit 2 on structurally-malformed result JSON (~35 min)

**What got done.** `sweep aggregate` and `sweep plot` document a "name the bad file and exit 2" contract for hand-edited result files, but the `try/except` around `SweepResult.from_dict(...)` only caught `json.JSONDecodeError` and `OSError`. A result that is valid JSON but structurally malformed — a non-object, a missing required field, or a wrong-typed `recall_at_k`/`embed_latency_ms` container — escaped `from_dict` as a raw `KeyError`/`TypeError`/`AttributeError` at exit 1, bypassing the contract. `from_dict` is the single validation choke-point, but only its `__post_init__` numeric-range guards raised the clean `ValueError` the CLI translates to exit 2; structural failures happen before `__post_init__`. Fixed by making `from_dict` validate structure up front (isinstance-dict, required keys, container-typed `recall_at_k`/`embed_latency_ms`) and raise a `ValueError` naming the offending field, converting coercion `TypeError`s to `ValueError`; both sweep commands now catch `ValueError` alongside `JSONDecodeError`. Mirrors the sibling `_read_corpus_jsonl` loader and the #79/#83 external-result-file threat model. Added parametrized CLI exit-2 lock tests (five shapes × two commands) plus `from_dict` unit tests; kept the happy-path over-rejection guard. Full suite green, ruff clean. PR #86.

**Why prioritized.** Static issue queue was exhausted (lco#97 JT-gated, rest headless demo captures), so work came from parallel fresh-lens dogfood hunts. Four lens families were empty across the priority-tier repos (metric/ratio formulas, sort/ordering, threshold operators) and seven repos (CLI/config-default drift); only the exception-type/message-accuracy lens yielded this — a valid-JSON-but-malformed-object leak against a documented exit-code contract, distinct from the already-fixed `isinstance`-after-`json.loads` container-parity class (#110/#114/#150). Reproduced firsthand on clean main before filing and fixing.

**Open questions / blockers.** None — ready for review.

**Next session:** ems `from_dict` is now hardened on the structural axis too (#29/#31/#47/#65/#79/#83/#85). Portfolio deeply saturated — four of five hunt lenses empty this run.

## 2026-07-09 (PM) — Issue #87: corpus build unwritable --out raised raw traceback at exit 1
**Duration:** ~20 min · **Branch:** `session/2026-07-09-1916-issue-87` · **PR:** (this run)

**What got done.** `emb-shootout corpus build --out <path>` called `write_jsonl` with no error handling, so an unwritable `--out` (a directory, read-only path, or missing parent dir) escaped as a raw `OSError` traceback at exit 1 — violating the documented 0-clean / 1-findings / 2-I/O-error exit-code contract. #75 had hardened this exact write path for every sibling subcommand (corpus validate, sweep aggregate, sweep plot), each with the identical `try/except OSError → exit 2` pattern and a `# ...(#75)` comment, but never touched corpus build; `main()` is a bare `return args.func(args)` with no global handler. Wrapped the `write_jsonl` call in `try/except OSError` → clean `failed to write {path}: {e}` on stderr + `return 2`, mirroring the aggregate/validate handlers. Added a CLI-level regression test (monkeypatched `os.replace` boom) asserting exit 2, no traceback, and destination-absent — fails pre-fix. Full suite 394 pass, ruff clean.

**Why prioritized.** Static issue queue exhausted; found via the sibling-incomplete-fix meta-lens (the highest-yield lens on this saturated portfolio). Reproduced firsthand (`corpus build --out <dir>` → `IsADirectoryError` traceback) before filing.

**Open questions / blockers.** None — ready for review.

**Next session:** ems CLI write paths are now fully swept for the exit-code contract (#75 validate/aggregate/plot + #85 from_dict structural + #87 corpus build). All CLI write sites translate OSError → exit 2. Don't re-sweep this class in ems.

## 2026-07-10 — Issue #89: sweep run bad-output exit-2 parity (~20 min, night)

**What got done.** `sweep run` wrote its result JSON via a bare `atomic_write_text` (`cli.py:133`), so an unwritable `--output` (parent is a file, an existing dir, a read-only dir) leaked a raw `OSError` as a traceback at exit 1 — violating the documented 0/1/2 exit-code contract. #75 hardened the corpus-read and sweep-aggregate seams; #87 completed corpus build; but both missed `sweep run`, the primary documented workflow and the last bare write seam among the four write-capable subcommands. Wrapped the write in `try/except OSError` → `failed to write <path>` + exit 2, matching its three siblings. Added `test_sweep_run_unwritable_out_exits_two` (fails pre-fix) and updated the existing routing test — which asserted the OSError *propagates* — to assert the caught-and-translated exit 2 (the patched `os.replace` still fires), matching the sibling aggregate routing test. Full suite green, ruff clean.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens (this portfolio's highest-yield lens). This closes the ems CLI exit-code-contract sweep: all four write paths now translate OSError to exit 2.

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #91: sweep plot unwritable-output exit-2 (the 4th write seam) (~20 min, night)

**What got done.** `_cmd_sweep_plot` caught only `RuntimeError` from `render_pareto` (matplotlib-missing → exit 3), never `OSError`. `render_pareto` does `p.parent.mkdir(...)` + `fig.savefig(...)`, either of which raises `OSError` on an unwritable `--out-png`/`--out-svg` (parent is a file, a read-only dir), so it leaked a raw traceback at exit 1 in violation of the documented `0 / 1 / 2` contract (`docs/architecture.md`). This is the **fourth** write seam: #90's message states the exit-2 write contract is honored by "the three sibling write seams (corpus build/validate, sweep aggregate)"; `sweep plot` writes PNG/SVG and was skipped by #75/#77/#85/#87/#90 — and unlike them had no unwritable-out test.

Added an `except OSError → "failed to write plot" + return 2` arm, keeping the existing `RuntimeError → 3`. Three tests (parent-is-a-file mkdir arm, read-only-dir savefig arm with a root-skip guard, and a valid-out regression) — all `pytest.importorskip("matplotlib")` because CI's `.[dev]` excludes the optional `plot` extra, so the render path is unavailable there. Full suite (398) + ruff green. Verified the repro firsthand before/after.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix / exit-code-contract lens. The ems write-seam exit-code contract is now complete across all four write seams.

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #93: non-string corpus field crashes sweep run at exit 1 (~18 min, night)

**What got done.** `_read_corpus_jsonl` — the fail-fast corpus reader `sweep run` uses instead of the collecting `validate_corpus` — checked `isinstance(obj, dict)` + presence of `chunk_id`/`text` but not that those fields are non-empty strings. Its sibling `validate.py:_validate_row` already flags both via the `non_string_`/`empty_` codes, so the two loaders disagreed on what a valid row is. A non-string `text` (e.g. an int) reached `_word_spans`' `_WORD_RE.finditer(text)` and crashed with a raw `TypeError` at exit 1, violating the 0/1/2 exit-code contract #75 established for this reader. (A non-string `chunk_id` didn't reliably crash — it silently produced a wrong-typed id, or could crash the retrieval sort's `(-score, chunk_id)` tiebreak only on a score tie; the agent's finding overclaimed that branch, so verifying firsthand mattered.)

Mirrored `_validate_row`'s required-pair schema in `_read_corpus_jsonl`: each of `chunk_id`/`text` must be a non-empty string, else raise the line-context `ValueError` the caller already maps to `error:` + exit 2. Four CLI-level parametrized tests (non-string text/chunk_id, empty text/chunk_id → exit 2, no traceback). Full suite green (402 passed); ruff clean. Reproduced firsthand before/after.

**Gotcha.** Ruff `PT006` requires a multi-arg `parametrize` to use a tuple argname (`("row", "bad_field")`), not a comma-string — matched the repo convention in `test_provider_batch_size_validation.py`. Ruff format also collapsed a wrapped `ValueError`; the repo CI runs `ruff format --check`, so format before pushing.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens (two-loader field-type parity). The fail-fast reader and the collecting validator now agree on a valid row (present + string + non-empty).

**Open questions / blockers.** None — PR ready for review.

## 2026-07-11 — Issue #95: validate embedder_name in SweepResult.from_dict (~18 min, night)

**What got done.** `SweepResult.from_dict` is the documented single validation choke-point for result JSON (#85; hand-editing results is an invited workflow, #75) and guards every other required field, but `embedder_name` — the one required field with no coercion below it — was assigned raw. A present-but-non-string value (int/null from a hand-edited result) slipped past the `except TypeError` arm and only crashed later at exit 1: a raw `AttributeError` in `aggregate_markdown` (`.replace`, the default markdown path) and a `TypeError` when sorting a batch of mixed-type names — both bypassing the "name the bad file and exit 2" contract. This is the exact shape #94 closed for `chunk_id`/`text` in the corpus loader.

Added the isinstance-str + non-empty guard in `from_dict` (raises `ValueError` naming the field; the CLI's `except ValueError` maps it to exit 2). Tests: `from_dict` rejects int/null/list/dict/empty names, and the shared `_malformed_result_payloads` fixture gains non-string + null cases so both the `sweep aggregate` and `sweep plot` end-to-end exit-2 tests cover it. Full suite + ruff green. Reproduced firsthand before/after (AttributeError exit 1 → clean `error:` exit 2).

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens on the 8 PRs merged in this run's Phase A (sibling of #94). Deferred a `__post_init__` programmatic guard — the run path always passes `embedder.name` (a str), and `from_dict` is the documented external-JSON choke-point, so filing that separately would be churn.

**Open questions / blockers.** None — PR #96 ready for review.

## 2026-07-12 — Issue #97: architecture.md lists 'pareto plot' but the command is 'sweep plot'
**Duration:** ~12 min · **Branch:** `session/2026-07-12-0951-issue-97`

- `docs/architecture.md` listed the CLI subcommand as `pareto plot`, but `plot` is registered under the `sweep` subparser (real command `sweep plot`, as the README uses). `emb-shootout pareto plot` failed with `invalid choice: 'pareto'`. Fixed the doc and added a lock test tying the documented plot command to the CLI grouping.

**Why this work, this session:** Seventh hit of the run — doc-drift lens on architecture.md CLI commands; a broken copy-pasteable command.

**Open questions / blockers:** none — ready for review.

**Next session:** Phase A merge PR for #97.

## 2026-07-13 (Night) — Issue #99: README package tree omitted pareto/plot/validate/io_utils
**Duration:** ~20 min · **Branch:** `session/2026-07-13-0543-issue-99` · **PR:** #100

- The README's `emb_shootout/` directory tree listed 5 of the package's 8 modules — `pareto.py` (#3), `plot.py` (#3), `validate.py` (#45), `io_utils.py` were absent even though the surrounding prose describes them. The tree's bare `foo.py` entries aren't markdown links, so `test_referenced_files_exist` skipped them, and nothing asserted the tree matches the package.
- Added the four modules and a code-tied lock parsing the fenced tree block and asserting its `*.py` entries equal the package's non-dunder module set (bidirectional), with an inverse parser/set-diff guard. `__init__.py` intentionally excluded (matches the tree's convention). Verified it flags exactly the four modules on the pre-fix README. Full suite 414 pass; ruff clean.

**Why this work, this session:** parallel Explore agents scanned the repos I hadn't touched tonight (aop/ems/vsas/pyasync) for count/field/tree drift; the ems README-tree gap was verified firsthand. 5th repo this night for the directory-tree-completeness variant (chunking #122 field-label, nextjs #83, leh #171, prs #123, ems #99) — the README tree is a second surface beyond architecture.md.

**Open questions / blockers:** none — ready for review.

**Next session:** still open from the same agent sweep — pyasync README tree missing `benchmark.py`/`io_utils.py` + a D-004 "no decorator-based registration" claim that contradicts `ToolRegistry.tool()`; vsas `weaviate-oss` vs the actual `weaviate` module dir. Check both README and architecture.md trees per repo going forward.

## Session 2026-07-13 (night) — issue #101: corpus validate exits 2 on non-UTF-8 corpus

`emb-shootout corpus validate` leaked a raw `UnicodeDecodeError` traceback at exit 1 on a corpus JSONL that isn't valid UTF-8, breaking the documented "exit 0 clean / 1 findings / 2 I/O error" contract. `validate_corpus` decodes lazily while iterating the file handle, outside the per-row `json.loads` try, so a non-UTF-8 byte raises there. `UnicodeDecodeError` subclasses `ValueError` — not `OSError` — and `_cmd_corpus_validate` caught only `FileNotFoundError`/`OSError`, so it escaped. The sibling read seams (`corpus build`, `sweep aggregate`/`plot`) already catch `ValueError`, which covers it; only `validate` caught the narrower `OSError`.

The fix adds an `except UnicodeDecodeError` clause → clean message + exit 2 (a whole-file decode failure is an I/O error, not a per-row finding, matching the `FileNotFoundError`/`OSError` siblings). Verified all three behaviors firsthand. Lock test added; full suite green, ruff clean.

**Why this work, this session:** Seventh hit of the night run — a *second-order, cross-repo* find: after shipping the prompt-regression-suite #125 `UnicodeDecodeError`-at-utf8-read-seam fix, a targeted hunt applied that same lens across the portfolio's Python loaders and surfaced this in embedding-model-shootout (the decode-failure mode is a `ValueError` subclass that slips past `OSError`-only catches). Verified firsthand before filing.

**Open questions / blockers:** none — PR #102 ready for review. (llm-eval-harness's validate handler was flagged as a same-class sibling; being verified next.)

**Next session:** Phase A merge PR for #101.

## 2026-07-14 (night) — Issue #103: atomic_write_text overflows NAME_MAX on a long basename
**Duration:** ~10 min · **Branch:** `session/2026-07-14-0752-issue-103` · **PR:** #104

The cross-repo `atomic_write_text` temp-name-overflow bug (fixed in `rag-production-kit#128` / `mcp-server-cookbook#96`): a destination basename near `NAME_MAX` (255 bytes) made the temp name `.<base>.<rand>.tmp` overflow and raise `OSError` ENAMETOOLONG, though a plain `write_text` succeeds. Reachable from the CLI `--out`/`--output` sinks. Verified firsthand; ported the `_cap_base_for_temp` 200-byte cap. Full suite (416) green.

**Why this work, this session:** Tenth hit — continuing the cross-repo atomic-write sweep (now fixed in rag, mcp, leh, chunking, lco, ems; prs + pyasync next; vsas deferred — it already received two PRs this run).

**Open questions / blockers:** none — PR #104 ready for review.

**Next session:** Phase A merge PR for #103.

## 2026-07-14 (night, issue #105) — embedder_name GFM cell escapes pipe but not newline (sibling of #79/#80)

`aggregate_markdown` escaped `|` in the free-form `embedder_name` cell but not `\n`/`\r`. A GFM row is a single physical line, so a newline in the name split one result across two physical lines and broke every row after it, corrupting the front-page `docs/benchmarks.md` table.

Reachability is identical to the `|` case already guarded at the same site: the escape comment documents `embedder_name` arriving from an external/hand-edited result file (`from_dict`, invited workflow #75) or a BYO Embedder name, and `from_dict` enforces only non-empty-string — no charset restriction. The pipe-escape (#79/#80) closed the column-delimiter class but left the row-delimiter class open. Fix: collapse `[\r\n]+ → " "` after the pipe-escape, matching the portfolio `md_table_cell` pattern (leh#134/rag#130).

**This corrects a stale auto-memory** that claimed the sibling emitters' newline gap was "unreachable churn, don't file" — that call was wrong for ems, and the decisive evidence is the pipe-escape sitting at the very same cell: if a cell already escapes one delimiter class for untrusted external input, the other delimiter class at the same cell is the same reachability, not churn. Verified firsthand via the real CLI (pre-fix a 2-row table emitted 5 physical lines; post-fix 4, well-formed). Full suite green, ruff clean. Shipped as PR #106.

## 2026-07-17 — Issue #107: from_dict accepts boolean metrics as fabricated 1.0

SweepResult's `__post_init__` rejects boolean numeric fields, but those guards
are dead on the `from_dict` loader path: from_dict coerces every field through
int()/float() before the dataclass is built, and because bool subclasses int,
`float(True)` is 1.0 by the time __post_init__ sees it. So a hand-edited result
JSON with `"recall_at_k": {"1": true}` silently became a perfect 1.0 recall on
the Pareto frontier. The portfolio's bool-is-int sweep had marked ems "already
bool guarded" — true, but the guards were placed after coercion, so ineffective
for the reachable loader path. Fixed by rejecting bools on the raw values in
from_dict before coercion (sibling of #94/#95). Shipped as PR #108.

## 2026-07-20 (night) — issue #109: boolean cost slipped through __post_init__

`SweepResult.__post_init__` guarded `cost_per_million_tokens` for finiteness and
sign but — alone among the numeric fields — never rejected `bool`. Since `bool`
subclasses `int`, a provider-supplied `True` cost passed the guard and landed as a
fabricated $1.0 point on the Pareto frontier. The just-merged #108 fixed the
`from_dict` loader path (rejecting a bool cost pre-coercion) but left the
`__post_init__`/direct-construction path — the centralized Protocol-implementer
validation site — exposed. Added the `isinstance(bool)` exclusion mirroring the
sibling fields; two tests. Found by a second-order sibling hunt on #108. PR #110.

## 2026-08-04 — Issue #112: the guard was on one of the two seams

`run_sweep` embeds twice — the corpus as one batch, then each query on its own
so per-query latency can be measured. The corpus call had an inline row-count
check. The per-query call, nine lines below it and against the same duck-typed
`Embedder` Protocol, was a bare `embedder.embed([q.text])[0]`.

What made this findable is that `_reject_non_finite_vectors`'s docstring says it
rejects "at the embedder-output seam (where the length check already lives)".
That sentence is true of one of the two seams, and reading it as a claim about
the seam rather than about a line is what sent me looking.

Both ways of breaking the contract were bad, and they were bad differently.

Too few vectors raised `IndexError`. `sweep run` catches `ValueError`, so it
escaped as a traceback at exit 1 instead of the documented exit 2.

Too many vectors was worse: `[0]` took the first row and asked no questions. A
provider that prepends or misorders one vector in a single-item batch produced
recall@1 of 0.0 where an honest embedder scores 1.0 — a plausible, entirely
wrong benchmark number, with no error anywhere. That is precisely the corruption
`_reject_non_finite_vectors` was written to prevent (its own comment: NaN yields
"plausible-but-wrong recall/NDCG" that the `SweepResult` range guard can't
catch), reached through arity instead of value, at the seam that check skipped.

It's reachable because the five shipped SDK providers each assemble their output
differently — sorting `response.data` by `.index`, reading
`response.embeddings.float`, extending from `response.embeddings`, mapping over
a numpy array — and not one of them checks that what came back has a row per
input. A truncated or partial batch response lands here.

The fix is one helper applied at both seams rather than a second inline check,
because the gap existed exactly because the two seams were separate expressions
of the same contract.

Three things about the tests are worth carrying forward.

The important test anchors the guard to the **wrong number** rather than to an
exception type: it performs exactly what the unguarded line did and asserts the
wrong chunk comes back. Without that, someone could later "fix" a regression
here by widening a catch while the silent-corruption path quietly returns.

My first CLI test was vacuous and I nearly shipped it. Its corpus fixture used
short texts, so `build_queries` exited 2 with `no corpus chunks have >= 6
words` — the same exit code the test asserts, for an entirely unrelated reason.
It passed on the unfixed tree. The lesson generalises: when asserting an exit
code that has more than one cause, pin the message too.

And the call-site lock parses with `ast` rather than grepping, because the
guard's own docstring quotes the expression it replaced and a text scan counted
that prose as a third call site. It failed on the first run for exactly that
reason, which is a decent argument for writing the lock before trusting it.

One thing changed that I'd said I'd leave alone: the corpus seam's message now
names the embedder and the seam kind. Nothing asserted the old wording, and one
shared message is the point of the helper — but it's a change, so it's in the PR
rather than buried.

Deferred to its own issue: the Protocol also documents "all vectors share
`self.dim`", and nothing checks that either.

435 passed. Shipped as PR #113.

## 2026-08-07 — the documented command didn't produce the documented number (#114)

The quickstart said to run the hash sweep with `--queries 200`. The committed
`results/hash.json` was made with 50. So anyone following the README got
recall@5 of 0.560 while the benchmarks table and the README's own prose said
0.520. The number was never fake — re-running with `--queries 50 --seed 42`
reproduces it to all sixteen digits of the NDCG — but no documented command
produced it.

Three snapshot tests cover this area and none of them could see it. One locks
the artifact's cells against the README prose. Another locks the aggregator's
rendering of the artifact into the benchmarks table. Together they form a
closed loop: prose agrees with artifact agrees with table, and the command
that generates the artifact sits entirely outside it. A set of artifacts that
all agree with each other says nothing about whether the documented way to
produce them works.

Then checking one assumption changed the whole fix. Before writing the obvious
regenerate-and-compare test, I looked at whether the corpus is committed. It
isn't — a recorded decision keeps it reproducible from source instead. Which
means the test would rebuild it, and the corpus is built out of the standard
library's own docstrings. So the interpreter is an input. On Python 3.11 the
corpus is 11,108 chunks and recall@5 is 0.580; on 3.14 it's 12,010 chunks and
0.520, with identical flags. The committed artifact records 12,010, so it came
from a 3.14-era stdlib — and CI runs 3.11 and 3.12. The published benchmark
isn't reproducible on either version CI actually runs.

That killed the test I was about to write. It would have failed in CI on every
run, and gating it on the interpreter would have made it always skip, which is
a failure mode this portfolio has already been bitten by. So this shipped the
half that doesn't depend on the interpreter: the documented flags are locked
against the metadata the artifact actually records, which needs no rebuild and
holds everywhere.

The rest is a decision, not a fix. Committing the corpus reverses the existing
decision; pinning a builder interpreter amends it; recording the Python version
in the result schema means regenerating a published benchmark row. All three
are the kind of call to escalate rather than make quietly at two in the
morning, so they're filed with the measurements attached.

One thing worth stating plainly, because it would be easy to overstate the
problem: the cross-provider comparison is unaffected. Within a single run every
provider sees the same corpus and the same seed, so the apples-to-apples claim
holds. It's the absolute numbers that carry an undeclared dependency.

## 2026-08-12 — two readers, one file, different answers (#117)

`corpus validate` failed a corpus with a duplicate `chunk_id`. `sweep run` read
the same file happily and wrote a benchmark artifact from it at exit 0. Two
readers over one format, disagreeing about whether the file was usable — in the
direction that publishes a number.

What found it wasn't reading the code case by case. It was a differential
probe: fourteen candidate corpora, both readers run over each, accept/reject
printed side by side. Two divergences fell straight out. That's the move to
reach for whenever a repo has two readers for one format, and it's much faster
than reasoning about either in isolation.

The harm is measured rather than argued. Retrieval scoring is id-equality, and
`build_queries` takes each query's expected id from the chunk its snippet came
from — so a second chunk carrying that id gets credit for retrieving the wrong
text. Duplicating one id raised recall@1 from 0.9600 to 0.9667.

Demonstrating that took three attempts, which is worth remembering. A small
corpus gave perfect recall, so only NDCG moved. A larger corpus with
well-separated documents showed no change at all, because the two id-twins
never appeared in each other's top-k. The demo only works with two strong
lexical competitors: to show that a collision inflates a metric, the collision
has to be engineered into the retrieval neighbourhood.

The reason it was missed is instructive. `_read_corpus_jsonl` already carried
the intent — "so the two loaders agree on a valid row" — and #75 unified the
row-level checks. Uniqueness isn't a row-level property. When a parity fix is
described as per-row, the question to ask is which properties aren't.

So the fix that matters isn't the duplicate check; it's the differential test
that drives both readers over an 18-input table and asserts they agree. Fixing
the duplicate case alone would close today's instance and leave the next one to
be found the same way. The single accepted difference — an empty file — is
pinned explicitly, together with the `build_queries` guard that keeps it from
reaching a benchmark.

One calibration note: an AST sweep for bare write seams flagged `emb_shootout/
plot.py` and all three `vector-search-at-scale` scripts. Every one was a false
positive — the `except OSError` lives one frame up, in the caller. A per-file
try-scan can't see that. Check the caller before filing.

## 2026-08-14 — a recorded dimension that described nothing (#119)

`SweepResult.embedder_dim` was copied straight off `embedder.dim` and never
reconciled with the vectors the embedder actually returned. A provider that
declares one dimension and returns another produced a clean, successful sweep
whose recorded dimension was fiction: declaring 1024 while returning
8-component vectors recorded `embedder_dim: 1024` at exit 0.

The detail that turns this from tidiness into a real defect is that the NDCG
*differs* between the honest run and the declared-8/actual-1024 run — 0.710
versus 0.662. The quality number genuinely depends on the real dimension while
the reported dimension is the declared one, so `results/*.json` pairs a real
measured score with a fabricated dim. Dimension is a first-class axis in the
README table, the JSON payload and the Pareto plot; a cost/quality/dimension
tradeoff is the entire subject of a shootout.

It was found by reading a whole docstring sentence. The `Embedder` Protocol
says "Return one float vector per input text. All vectors share `self.dim`."
#112 enforced the first clause and wrote a long, correct docstring about why an
arity mismatch yields a plausible and entirely wrong benchmark number with no
error anywhere. The second clause had no guard and fails identically. When a
fix enforces a docstring, read the rest of the sentence — the next clause is
the sibling.

The sharpest piece of evidence was a comment citing a check that doesn't exist.
`SweepResult.__post_init__` justified its `embedder_dim` type guard with "NaN/
Infinity in dim makes `len(vec) == dim` always false" — and grepping the whole
package turned up no `len(vec) == dim` anywhere. It appealed to a downstream
consumer that was never written. That's the strongest form of the
prose-assertion lens: not a comment that overstates what the code does, but one
that reasons about a guard which isn't there. The comment is corrected and the
consumer now exists.

`cosine`'s existing length guard structurally could not catch this, and the
reason generalises: it compares *two* vectors, so it only fires when corpus and
query vectors disagree with each other. The reachable case is uniform — a
provider hardcodes `DEFAULT_DIM` and the upstream model's output size changes —
and uniformly-wrong vectors are perfectly self-consistent. A pairwise
consistency check cannot catch a uniform error.

The guard is wired at both embed seams, because #112 had already established
that the batch corpus call and the per-query call are two separate expressions
of one contract, and that guarding only one is how the arity gap survived.
There's a test with an embedder that's honest on the corpus pass and wrong on
the query pass.

Left alone deliberately: the six provider constructors validate `batch_size` in
full parity (I checked all six) but not `dim=`. A range check on the kwarg
would be strictly weaker than a seam check whose whole subject is agreement
with the returned vectors.

Two process notes. I chained `ruff check` into the same command as the commit
and pushed before reading its output — it had found three lint errors, and a
second commit was needed. Read the lint result before committing, not
alongside. And `Chunk` takes six required fields while `Query` takes
`expected_chunk_id` (singular), which killed two probe attempts; check
`inspect.signature` first when stubbing a repo's dataclasses.

## 2026-08-19 — a `max()` floor laundering a bad type past its own guard (#121)

I had just shipped chunking-strategies-lab#158 in this same run, and
`chunking`'s comment names its mirror: "Mirrors the `run_sweep` `k_values`
guard in embedding-model-shootout (#28)." So I went and read the sibling. That
is a lens on its own — when a comment names a counterpart in another repo, go
look at the counterpart.

`run_sweep`'s `k_values` gate checks sign and duplicates, not type. What makes
this one more interesting than the chunking version is *why* the gap survived:
the complete rule already lives twice in the same module. `ndcg_at_k` and
`retrieve_top_k` both carry `not isinstance(k, int) or isinstance(k, bool) or
k <= 0` from #31. Neither can be reached with the operator's value, because
`retrieve_top_k` is called with `max(max_k, 10)` — and `max(True, 10)` is `10`,
`max(2.5, 10)` is `10`. The floor launders the bad type away before the only
type guard in the file can see it.

The measured consequence is the part worth remembering:

```
k_values=(2.5,)   -> TypeError: slice indices must be integers ...   (raw)
k_values=(20.5,)  -> ValueError: k must be a positive integer; got 20.5
k_values=(3.0,)   -> TypeError: slice indices must be integers ...
k_values=(30.0,)  -> ValueError: k must be a positive integer; got 30.0
k_values=(True,)  -> no error at all
```

The same defect, and the diagnostic is decided by which side of 10 the typo
falls on. The default `k_values` is `(1, 5, 10)`, so every default value sits
in the range with the worse one. The general shape: when a value passes
through `max`/`min`/a clamp/an `or` before reaching its guard, the guard may
never see what the operator actually typed.

`(True,)` was the loudest case. The sweep completed, `retrieved_ids[:True]`
took one element, and `to_dict` emitted `{"True": 0.5}` — which
`SweepResult.from_dict` then rejects with `invalid literal for int() with base
10: 'True'`. The writer produced a result file its own reader refuses, and
`_aggregate_ks` would have unioned that key into a `recall@True` column in the
committed comparison table. `__post_init__` validates `recall_at_k`'s *values*
exhaustively and never looks at a key, while `from_dict` coerces keys with
`int(k)`.

Two cases turned out to be covered only by accident, and both are now
recorded. `(1, True)` was rejected by the *duplicate* check, because
`list((1, True)).count(1)` is 2 (`True == 1`) — a check written for an entirely
different purpose, which never covered `(True,)` alone or `(2, True)`. There is
now a test that says so, so nobody reads it as type coverage. And `nan`/`inf`
were caught downstream in `ndcg_at_k`, whose message names `k` rather than
`k_values` — right outcome, wrong frame and wrong noun.

I left `max(max_k, 10)` alone. The floor exists so NDCG@10 always has ten
ranked results, which is correct; the fix is to reject the bad value before it
gets there.

## 2026-08-20 — the Pareto frontier ranked a model on a measurement it never took (#123)

`pareto._recall_at_5` was `recall_at_k.get(5, 0.0)`. The important thing about
that default is that `0.0` is the *worst possible* value on the frontier's
quality axis — so it doesn't abstain, it ranks the model last. A default that
lands at an extreme of the comparison is not a neutral default.

Measured, with a model whose real recall@1/3/10 is 0.95 / **0.97** / 0.99 but
which was swept at `k_values=(1, 3, 10)`: at $0.50/1M it was dominated by, and
dropped from the frontier in favour of, a model scoring **0.12** at k=5. At
$0.02/1M it survived on the cost axis alone and was simply plotted at `0.0` on
the quality axis of the headline figure.

My first hypothesis was that it would *always* vanish, and the first probe
disproved that — the cheapest point survives regardless. I rewrote the probe
with both cost positions and the issue states two distinct consequences rather
than the one I'd assumed. Worth doing before writing the issue text, not after.

The bigger lesson was procedural. A pre-existing test,
`test_missing_recall_at_5_treated_as_zero`, had *named and asserted* the old
behaviour. I didn't know that when I filed, and what surfaced it was running
the whole suite rather than just my new file. So: run the whole suite before
believing a behaviour is unguarded.

Deciding to proceed anyway needed an argument, not an assumption. That test's
comment described the mechanism but gave no reason to want it — no rationale,
no linked issue, and no core decision behind it. D-008 fixes the axes as cost ×
recall@5 and says nothing about substituting a value for a measurement never
taken. A test that pins observed behaviour isn't the same as a decision, but
the distinction has to be argued.

I handled it in the open: posted a correction on the issue saying the issue as
filed had failed to mention the asserted behaviour, gave the reasoning for
overriding it, named the defensible opposite reading, and noted it's cheap to
revert. The test was rewritten in place — same scenario, opposite expectation,
with the old expectation recorded verbatim in its docstring — rather than
deleted.

I also deliberately stopped short of parameterizing the frontier's `k`. That
would be a D-008 revisit, since the decision names recall@5 specifically.
Failing loud is correct under D-008 as it stands, and it surfaces the question
if it ever matters.

The `aggregate_markdown` half was the direct sibling of
chunking-strategies-lab#160, fixed earlier in this same run — except here
`_aggregate_ks` already took the union of k, so only the fill was wrong.

**Why this work, this session:** the static `priority:high` queue was globally
empty. Two thorough empty hunts in `vector-search-at-scale` first — exact
cosine ties are unreachable with the shipped Gaussian corpus (zero across five
workload shapes × 200 queries, minimum boundary gap ~300 ulp), and
`_percentile` matches numpy's linear method exactly across 30 cases.

**Open questions / blockers:** whether a missing k=5 *should* be refused is
ultimately JT's call; the reasoning and the revert path are both on the issue.

**Next session:** `#115` and `#111` remain open decision-revisits.

## 2026-08-20 — second pass on #123: the renderer had four more of them

After shipping the first commit I ran a portfolio-wide grep for the pattern I
had just fixed — `.get(<key>, 0)` — and it returned four more sites in
`plot.py`, the actual figure, plus one in `cli.py`. The first commit had fixed
`pareto.py` and `sweep.py` only.

They were already unreachable for a missing k=5, because `render_pareto` calls
`pareto_frontier` first and that now raises. But only by call order. A
guarantee that depends on statement order is not a guarantee: a reordering, or
a future path that skips the frontier, brings the fabricated coordinate back,
and a reader has no way to see the dependency. All four now go through the
shared accessor, so it is structural.

`cli.py` got a deliberately different treatment — a direct `recall_at_k[5]`
index rather than the raising accessor. That print happens *after* the result
file is written, so turning a successful sweep into an exception at the print
step would be worse than the bug. The command hardcodes `k_values=(1, 5, 10)`,
so a `KeyError` is only reachable if that tuple changes. Match the failure mode
to where in the flow the code sits.

My first version of the lock failed on the repo's own explanatory prose: a
substring scan for `.get(5, 0.0)` matched `pareto.py`'s docstring, which quotes
the old expression to explain why it was removed. Prose about a bug is not the
bug. Rewrote it to parse the AST and match only real call nodes. That is the
second time in this run a doc lock flagged the text explaining its own fix —
the `nextjs` 50/50 lock did the same thing — so it is worth treating as a rule.

`#111` records that the plot/CLI render tests never run in CI, which is why the
AST source lock is the part that always executes; the two behavioural render
tests `importorskip` matplotlib.

**Why this work, this session:** it is the same issue, caught by sweeping for
the pattern after shipping rather than before.

**Open questions / blockers:** none beyond those on #123 itself.

**Next session:** unchanged — `#115` and `#111` remain open decision-revisits.

---

## 2026-08-24 — Issue #125: `ndcg_at_k` validated `k` and not `relevances`

**What got done.** `ndcg_at_k` is exported in `__all__` and documents a range.
#31 hardened `k` in this exact expression — `not isinstance(k, int) or
isinstance(k, bool) or k <= 0` — and left `relevances`, the other operand,
unchecked. Measured:

```
relevances        k          ndcg   in [0, 1]?
[1, 1, 0, 0]      4      1.000000   yes
[3, 2, 1, 0]      4      1.000000   yes    graded was always fine
[-10, 3]          1     -3.333333   NO
[-1, 20]          1     -0.050000   NO
[-1, 1]           2     -1.000000   NO
[inf, 1]          2           nan   NO
[nan, 1]          2      0.000000   yes -- and that is the problem
["1", "0"]        2     raw TypeError, outside the ValueError contract
```

**Three rows the issue didn't have.** The `inf` and the float/bool acceptances,
and — the quietest and worst — the NaN row. `_dcg` yields NaN, `ideal > 0` is
`False` for NaN, so the `ideal <= 0` fallback fires and the function returns a
clean `0.000`, indistinguishable from "nothing relevant was retrieved". A
fallback meant for one degenerate case was doubling as a silent catch-all for a
corrupt input. Same shape as the extreme-default class #123 closed, where an
unmeasured recall scored `0.0` and was *dominated* on the Pareto frontier rather
than excluded from it.

**I also corrected the issue's own table.** It listed `negative mixed` at `k=2`
as `0.000000 / in range`. The list it must have used is something like
`[-1, 0]`, which hits the `ideal <= 0` fallback; `[-1, 1]` actually gives
`-1.000000`. Two different routes to two different wrong answers — worth re-running
a filed table rather than trusting it.

**Why validate rather than widen the docstring.** The issue offered both. The
decisive argument turned out to be one function away:
`SweepResult.__post_init__` already enforces `0.0 <= ndcg_at_10 <= 1.0` with a
`ValueError`. The consumer treats the range as a hard contract while the
producer only promised it in prose — so a caller composing them got
`ndcg_at_10 must be a finite number in [0, 1]`, a message naming the *field*
rather than the relevance list at fault. When the choice is "validate the input"
versus "widen the docstring", grepping for a consumer that already enforces the
documented range settles it.

Graded non-negative gains stay accepted (`[3, 2, 1, 0] -> 1.000`, the issue's
second acceptance criterion). The docstring is corrected too: the bound is a
property of non-negativity, not of binariness, and it used to claim less than
the code delivers in one direction while claiming more in another.

**A process slip worth recording.** I ran the anti-vacuous revert *before*
committing, and `git checkout -- emb_shootout/` discarded the uncommitted fix; I
had to reapply the whole patch. Commit first, then revert, then restore. That
rule is already in my notes and I still slipped on the eighth issue of the run.

**Tests.** 32 new; 14 fail against a one-line narrowed revert. Suite 502 → 534
green, ruff clean.

## 2026-08-25 — #123's "don't invent benchmark numbers" rule covered 1 cell of 8 (#127, D-010)

**What got done.** #123 fixed `.get(k, 0.0)` for `recall_at_k` because it
"published a number for a measurement never taken". Written out as a grid, that
fix reached one cell of eight — two aggregate functions × four fields:

|  | `recall_at_k` | `corpus_total` | `query_p50` | `query_p95` |
|---|---|---|---|---|
| `aggregate_markdown` | fixed | `0.0` | `0.0` | `0.0` |
| `aggregate_json` | `0.0` | `0.0` | `0.0` | `0.0` |

All eight now report absent as absent: an em dash in markdown, `null` in JSON.

**The tell.** `aggregate_json`'s docstring says it is "JSON-shaped aggregation
*parallel to* `aggregate_markdown`" and that its rows are sorted alike "so a
downstream consumer can cross-check the two formats line-by-line". That is a
prose assertion that two implementations agree, and it was false on exactly the
cell #123 was about — markdown `—`, JSON `0.0`, same input, same cell. The JSON
is what CI parses.

**The harm that turned out to be worse than the one in the issue title.** For
latency, the fabricated `0.0` is not merely wrong, it is the *best possible
value*. A provider that reported no timings was published as `0` ms corpus embed,
`0.0` ms p50, `0.0` ms p95 — the fastest row in the table, in both formats. The
same constant `0.0` is the bad end of the range for recall and the good end for
latency: one default, two opposite lies.

**The spelling is per format, deliberately.** Markdown keeps the em dash because
markdown has no spelling for absent. JSON uses `null` because it does, and
because `null` keeps the field numeric-or-null for a typed consumer rather than
turning a number column into a string column. Not an omitted key: a missing key
and a null key are different contracts, and the column set is a property of the
aggregate — the union of every result's `k` — not of an individual row.

**Open questions.** None. Rejecting a partial `embed_latency_ms` at `from_dict`
was considered and rejected for the reason #123 gave about its own case: a sweep
result is a reported measurement, and a provider that legitimately cannot time
its calls should still be comparable on recall and cost.

**Tests.** 8 new (`tests/test_aggregate_absent_cell_parity.py`). The parity test
parses the markdown table back out and compares its absent cells to the JSON's
nulls — a differential assertion derived from each format's own output rather
than a restatement of the rule — and its row parser asserts column count, so
#83's alignment invariant is re-pinned for free. The test that matters most is
`test_a_measured_zero_is_still_rendered_as_zero`: a guard that rendered every
falsy value as absent would satisfy every parity assertion and be just as wrong.
Suite 534 → 542 green, ruff clean, and the committed `docs/benchmarks.md` is
byte-identical.

## 2026-08-26 — every value guarded, the key axis a bare coercion (#129)

**What got done.** `SweepResult.from_dict` read `recall_at_k` back with
`{int(k): float(v) ...}` and validated nothing about the key.
`_coerce_recall_keys` now requires the canonical spelling and delegates the range
check to `validate_k_values`, extracted verbatim from `run_sweep`.

**Sixth issue of the run, and the second from one grep.** The portfolio sweep for
`{k: f(v) for k, v in ...}` landed on `chunking-strategies-lab/metrics.py` and
`embedding-model-shootout/sweep.py`, and both were real.

**The sharpest framing was a contrast inside one function.** `from_dict` names
the field for every bad *value* — `recall_at_k[5] must be a finite number in
[0, 1]; got nan`. The `[5]` in that message is the key, and it was already the
coerced one. When a function is meticulous on one axis, the other axis is the
place to look.

**The extraction was argued by the code's own comment.** `#121` observes that the
complete k rule "lives TWICE in this module", in `ndcg_at_k` and
`retrieve_top_k`. Adding a fourth inline copy in the loader would have been the
worst available answer. A comment counting its own duplicates is an argument for
extraction handed to you — and the design precedent was a sibling repo:
`chunking-strategies-lab#149` extracted `validate_ks` for exactly this, and
`#169` there made its loader the third caller twenty minutes earlier tonight.

**Reachability was the module's own claim.** `from_dict`'s comment says
hand-editing result files is "an explicitly invited workflow (#75)".

**Test technique, reused and extended.** `csl#169`'s trick — monkeypatch the
shared validator to a no-op and assert the bad value gets through the *reader* —
plus a second test asserting the `run_sweep` direction, so the extraction cannot
rot into a loader-only helper. Assert both ends of a shared rule.

**A control that earned its keep.** The change claims to touch keys only, so
there is an explicit block pinning that the value-axis messages are unchanged. A
change that claims to touch one axis should pin the other one.

**Pre-existing and not mine.** mypy reports 4 findings on this repo on `main`
too — `sweep.py:148`, `corpus.py:355`, and two matplotlib import stubs. Verified
by stashing; stated in the PR rather than quietly ignored. mypy is not in this
repo's CI gate.

**Tests.** 31 new. Neutering the canonical-spelling check turns 12 red, the
`validate_k_values` delegation 4, with no control affected in either. Suite
542 → 573 green, ruff clean.


## 2026-08-27 - #131: three guards at one seam, and the fourth failure mode

`run_sweep` already validated three things a provider's `embed` can hand back
that would corrupt a published score: the wrong number of vectors, a vector of
the wrong length, and a non-finite component. All three at the same seam, all
three applied to the corpus and the query side alike. A tidy uniform grid like
that is an invitation to ask what is not in it, and the answer was a vector of
all zeros.

The reason it was missing is the interesting part. `cosine` maps a zero norm to
`0.0` on purpose, and the retrieval sort names that as a dependency it relies on
for finiteness. So a deliberate downstream accommodation is exactly why the
upstream guard never got written - the zero vector never crashed anything, so it
never looked like a problem. Worth grepping for comments that say "X is safe
because Y handles it", and asking whether Y *handles* it or merely *survives* it.

What it produces instead of a crash is a number. An embedder returning nothing
but zeros scored `recall@1 = 0.167`, `recall@5 = 0.833`, `ndcg@10 = 0.551` and
exited 0. That is exactly `k/N` - the arithmetic of a fixed arbitrary ordering,
not of retrieval - because every similarity ties and the ranking falls entirely
to the chunk-id tiebreak. When a metric lands on a suspiciously clean ratio, it
is worth deriving it; a closed form means the data did not participate.

And the sharpest bit: `#73` had removed the only symptom. It added that tiebreak
so ranking would be a pure function of `(similarity, chunk_id)` - a correct
determinism fix. But when every similarity is equal, a tiebreak is not a
tiebreak, it is the whole ranking, so the all-zero result is bit-identical across
corpus shuffles. The score that would once have jumped around under reordering is
now stably meaningless, and stability is what a reader takes as evidence that a
number is real. Not an argument against `#73`. An argument that a determinism fix
and a validity check are different guarantees, and that having the first can hide
the absence of the second.

Scoping held the line in the two places it usually slips: exactly zero-norm
rather than "small norm", because a threshold is a number nobody measured; and a
zero *component* is not a zero vector, because scoping to components would reject
any sparse embedding. Both non-cases got their own pinned test.

`llm-eval-harness` D-017 had settled this same question for its own embed seam
this very morning - a zero embed vector means uncomparable. Shipping a decision
in one repo is a reason to grep the siblings for the same seam.

## 2026-08-31 — Issue #133: `SweepResult` copies its mutable fields in
**Duration:** ~1 session block · **Branch:** `session/2026-08-31-0835-issue-133`

- `frozen=True` refuses `r.recall_at_k = {}` and does nothing about the caller's own reference to the dict it passed. All three mutable fields were aliased, so `recall[5] = 999.0` and `recall[1] = nan` and `latency = -1.0` all landed inside a "frozen" result — and `to_dict` carried them into `results/*.json`, the README table and the Pareto plot.
- The severity is not the aliasing itself: it is that `__post_init__` runs five validation loops over exactly these containers, added across #29/#31/#65, each with a written argument about a corrupt number reaching the Pareto comparator. Every one of them was a one-time check on a container someone else could still edit.
- **The class had already defended the opposite direction and said so.** `to_dict`'s comment reads "`notes` is copied to a fresh list so caller mutation of the returned dict doesn't bleed back into the frozen dataclass". Out was copied; in was not.
- The copy runs *before* the guards, so the container that gets validated is the container that gets stored. And `notes` elements must now be `str` — that is what makes the shallow copy complete rather than approximate, since the two dict loops prove their values are numbers and `notes` had no such proof. Measured: a nested list survived a shallow copy, and `from_dict` accepted `[1, ["nested"], {"k": "v"}]` and round-tripped it into the markdown table.
- 19 new tests, 583 → 602 green. Reverting each copy in turn turns a distinct subset red; dropping the `notes` check turns 9 red.

**Why this work, this session:** triaging `portfolio-ops#71`'s cross-repo worklist, which is explicit that a `GAP` is a candidate until reachability is checked. These were the three rows in the one listed repo without an open PR this run — four of the other five already have one, and a second same-repo PR collides on the append-only `MEMORY/` files.

**Open questions / blockers:** none. The other 18 rows of #71 stay for the next run, with this triage reported back there.

**Next session:** #115 and #111 remain, both gated on a JT decision.

## 2026-09-02 — #135: one input class defeated all three write guards at once

`io_utils._cap_base_for_temp` shortens a destination's basename before it goes
into the temp filename `.<base>.<random>.tmp`. Its comment says "Budget is in
BYTES (NAME_MAX is a byte limit)", and that is true. The code under it counted
`base.encode("utf-8")` with the strict error handler, which is a *different*
set of bytes from the ones NAME_MAX limits.

The two counts agree for every name that is valid UTF-8. They disagree for the
rest by raising. POSIX path bytes — and `sys.argv` — decode through
`surrogateescape`, so a byte that isn't valid UTF-8 arrives as a lone surrogate
in U+DC80–U+DCFF, and strict encoding refuses it. `corpus validate --out
$'report\xff.txt'` was enough: the cap raised `UnicodeEncodeError` before it
ever got as far as measuring anything.

**The interesting part is what the guards had already been swept for.**
`_cmd_sweep_run`'s comment states its own completeness: "This is the one write
seam #75/#87 never reached; the sibling seams (corpus build/validate, sweep
aggregate) already honor the exit-2 write-failure contract". That is accurate,
and it counts *seams*. Every seam is guarded — against `OSError`. But the
population the contract is about is *ways an operator-supplied `--out` can fail
to be written*, and an unencodable name is a member of that population which
isn't an `OSError` at all. So it walks past all three sites together. A complete
sweep over sites is not a complete sweep over the class.

For `corpus validate` the cost isn't noise. The command ends
`return 0 if report.ok else 1`, and `docs/architecture.md` documents 0/1/2, so
the leaked exit 1 means *the corpus has findings*. Measured in a real process
against the same single well-formed row the existing
`test_corpus_validate_unwritable_out_exits_two` uses, the pre-fix run returns rc
1 with a `UnicodeEncodeError` traceback — a gating job reads "your corpus has
findings" over a byte in the filename. That is the third repo in a row where
exit 1 carries a content meaning, after `chunking-strategies-lab` and
`prompt-regression-suite`.

The fix is one line: measure with `os.fsencode`, the filesystem encoding plus
its own error handler, which is exactly what the kernel receives.

**On testing.** The CLI assertion runs in a subprocess, and that is load-bearing
twice over. It gets the real `sys.stderr` (`errors="backslashreplace"`) instead
of `capsys`'s strict-encoding buffer — which in the sibling
`prompt-regression-suite` work manufactured a convincing second "bug" that
doesn't exist on the shipped CLI. And it exercises the actual argv road, since
`subprocess` fsencodes the argument and the child decodes it back with
`surrogateescape`.

The host must not decide the verdict either: ext4 accepts any non-NUL byte in a
filename so on CI the write succeeds and the exit is 0, while APFS returns
`EILSEQ` and it is 2 through the existing guard. Both are correct statements
about the corpus, so what is asserted is "never 1, and if nothing was written it
is 2". The pure-function half is a variant table over short/long crossed with
ASCII, multibyte, surrogate-bearing and mixed, asserting the capped name is a
character-boundary prefix, within budget, and **maximal** — that last one
because a cap returning `""` for everything satisfies the first two.

Reverting the single measurement line turns 9 of the 15 new assertions red and
leaves the 6 encodable-name controls green.

**Why this work, this session:** found by grepping the portfolio for
`_MAX_TEMP_BASE_BYTES` after hitting the same defect in `llm-eval-harness#226`.
Both of this repo's own open issues are decision-revisits needing JT, so this
class was the actionable work here.

**Open questions / blockers:** none. Note for future sessions: this repo's
`.venv` has no `mypy` installed, so `ruff check` and `ruff format --check` are
the local gates.

**Next session:** the remaining copies of the helper live in
`vector-search-at-scale`, `python-async-llm-pipelines`, and
`mcp-server-cookbook`'s `filesystem-sandbox-py`.

## 2026-09-03 — #137: the caption asked the frontier and answered for the results

`render_pareto` picked its default title from
`len(distinct_frontier_coords) < 2`. That value is a property of the
**frontier**; the sentence it selected — "all points co-located on at least one
axis" — claims something about **all results**. The two coincide only when the
frontier is the whole population.

They come apart in the case this repo exists to produce. When one model
dominates every other, the frontier collapses to a single point over results
spread across both axes, and the figure was captioned with a denial that any
separation existed. Two of five measured cases stated the opposite of the data,
and they were the interesting two: "one model wins" is the headline result of a
shootout.

**The picture was right, which is why nobody saw it.** The plot correctly drew
one highlighted point and correctly skipped the polyline; only the caption
lied. A wrong string next to a right figure does not read as wrong.

The polyline condition is untouched. It asks "can I draw a line through these
points", which is genuinely a frontier property — one computed quantity was
answering two different questions and only the second one was wrong. It now
lives in `_should_draw_polyline`, whose docstring states why it is *not*
`not _is_colocated(results)`: once the title stops asking a frontier question,
making the polyline "consistent" is the tempting next move and it is a
different question.

Second defect in the same function: `set_ylim` clamped its upper bound to the
recall domain and not its lower, so recalls near zero drew an axis running to
−0.02 — a region `SweepResult.__post_init__` refuses to store. The guard
covered one operand of the expression it protects.

**Where the tests live matters here.** `plot.py`'s render path has no CI
coverage (#111, gated on D-008 and JT's call), which is how a caption stating
the opposite of the data survived. Rather than wait on that decision, the title
and axis choices are now pure functions of two lists, so they are checked in
the standard matrix with no `plot` extra. That does not resolve #111; it stops
these two decisions depending on it.

Two things I got wrong along the way, both corrected by running rather than
reasoning. I assumed two models at the same cost would give a two-point
frontier — they do not: the higher-recall one dominates, so co-located results
always collapse to a single distinct coordinate. Then I asserted the frontier
had length 1, and the identical-coordinates row has *two* results on the
frontier and *one* distinct coordinate. That is the same unit confusion this
issue is about, one level down, in my own test.

And one thing I deliberately did not do. Swapping the polyline's call site to
the results predicate leaves the suite green; I checked why, and the only
disagreement produces a degenerate one-point dashed line, which renders as
nothing. There is no harm to assert, so I recorded the difference in the
predicate's docstring and said so in the PR rather than inventing a source-text
lock for a consequence-free substitution.

**Next session:** both remaining open issues (#115, #111) are JT-gated
decision-revisits.

## 2026-09-08 — Issue #139: the shipped figure had negative-cost ticks
**Duration:** ~25 min · **Branch:** `session/2026-09-08-1531-issue-139`

- `docs/pareto.svg` — the figure this repo ships and the README links — carried
  x ticks at **−0.04** and **−0.02**. Negative cost per million tokens, a value
  `SweepResult.__post_init__` refuses to store.
- `_axis_limits` was right. It was not called: `if len(results) > 1` skipped the
  clamps entirely for a single result, and the sole committed result has
  `cost_per_million_tokens: 0.0`, so the shipped figure is drawn on exactly that
  branch. Three of six measured single-result rows draw outside a domain the
  dataclass enforces — recall 0.99 → `ylim (0.9356, 1.0445)`, recall 1.0 →
  `(0.945, 1.055)`, cost 0.0 → `xlim (−0.055, 0.055)`.
- **#137 fixed a guard that covered one operand; this was the same shape one
  level up** — a guard covering one *branch* of the call site, and the branch
  the repo ships from.
- **The condition guarded a problem its callee had already solved.**
  `len(results) > 1` reads as "one point needs no padding", and `_axis_limits`'
  pads have floors (`max(0.05, …)`, `max(0.02, …)`), so a zero spread already
  yields a real range. A defensive condition whose hazard is handled downstream
  is pure subtraction.
- **Test the drawn thing, not the computed one.** The existing test file tests
  `_axis_limits` directly and passes against the unfixed code, because the
  function was never wrong. The new tests spy on `plt.subplots` to capture the
  `Axes` object `render_pareto` builds and read the limits off it.
- **And the check that would have caught it reads the committed bytes.** The
  render tests `importorskip("matplotlib")`, and #111 leaves the render path
  uncovered in CI — so the artifact lock parses `docs/pareto.svg` as text and
  needs nothing installed. A shipped artifact is testable without the tool that
  made it.
- Four neighbours built and run: the condition restored (12 red), clamping at
  the call site instead of in `_axis_limits` (13 red), the pad floors removed
  (15 red), and the original committed SVG restored — which trips the artifact
  lock alone. Suite 662 → 692.
- One negative result worth keeping: I first hunted the x lower bound *inside*
  `_axis_limits`, expecting #137 to have clamped only y. It clamps both. #137
  got that part right; the whole gap was at the call site.

**Why this work, this session:** embedding-model-shootout had no actionable open
issue and had not been touched since 2026-09-02, so the hunt was the work, and
the entry point was its most recent merge.

**Open questions / blockers:** none. This does not resolve #111.

**Next session:** nothing outstanding in `plot.py`'s axis handling.

## 2026-09-09 — Issue #141: the reason was written down and applied to one of three arguments
**Branch:** `session/2026-09-09-0835-issue-141`

Every real provider carries #33's comment verbatim: validate `batch_size` before
the lazy import, so a misconfigured caller gets a fast `ValueError` instead of a
slow ImportError-then-network-init, *and* so the check is testable without the
optional extra installed. Both halves cover `dim` and `cost_per_million_tokens`
exactly as well, and neither was validated in any of the five.
`HashEmbedderProvider` — the dep-free reference in the same package — validated
its own `dim`, so the provider nobody pays for was stricter than the ones an
operator does.

The second reason turned out to be measurable on this host without installing
anything. `batch_size=0` raises `ValueError` from all five; `dim=-1` and
`cost=nan` raise `ImportError`. A misconfiguration that raises `ImportError` on a
bare host is one no hermetic test can express — the absence of a possible test
was itself the finding, and the new test file is that table.

The first reason has a price attached. With the extra installed, a `nan` cost
constructs cleanly, the client initialises, and the sweep runs — BGE downloading
~110MB of weights, the three API providers billing for every corpus *and* query
embedding — before `SweepResult.__post_init__` refuses it. The guard is in the
right place for correctness and the wrong place for a misconfigured caller.

The counter-argument was already in the code: `SweepResult.__post_init__` says
implementers benefit from the central check "without copying the validation per
provider". That is true, and it is why the fix is a shared module rather than
three checks pasted into five files. The central check gives correctness; #33's
reasons are about *when* and *testability*; all three hold at once only if the
rule is shared. The change also *removes* duplication — the `batch_size` rule had
six copies, and pasting would have made eleven.

The rules are derived from the downstream ones rather than written afresh,
because a provider-side rule even slightly stricter would refuse a sweep the
harness would have accepted — worse than the gap. There is a test asserting the
shared predicate accepts exactly what `SweepResult`'s two arms accept, and making
it stricter turns four pre-existing `test_sweep.py` rows red.

**Why this work, this session:** the repo's one open issue is maintainer-gated,
so the hunt was the work. The providers package had one issue per module and the
least-read surface in the repo.

**Open questions / blockers:** none.

**Noted, not smuggled in:** `queries.py` and `sweep.py` spell the same
positive-int message at five more sites. Same rule, different subsystem, with
pinned messages of their own — a separate migration.

---

## 2026-09-10 — every field's value was validated, and no field's identity (#143)

**Focus:** `SweepResult.__post_init__`, and the two rules `from_dict` had that
it did not.

**What got done.** This class has been completed one field at a time — #29/#31
gave it cost, dim and the counts; #31 again the recall and nDCG values; #65 the
latency values; #133 the `notes` elements. Every one of those is a rule about a
**value**. `from_dict` validates two things about **identity**: `embedder_name`
must be a non-empty string, and every `recall_at_k` key must be the canonical
spelling of a positive integer. The constructor checked `embedder_name` *not at
all* — the only field in the class with no guard — and checked no key of either
dict.

The reason it was missed is worth keeping: `embedder_name` is the one field with
no interesting numeric question to ask, so every value-axis sweep walked past
it. A field with no value rule is the one a value sweep skips.

And `from_dict`'s guard comment was an accurate bug report about the other path.
It says a non-string name "only crashes later at exit 1: a raw `AttributeError`
in `aggregate_markdown` (`.replace("|", ...)`) and a `TypeError` when sorting a
batch of mixed-type names". Both were reachable through the constructor and both
are now measured. The cost guard two fields down had already closed exactly this
asymmetry and said so — "`from_dict` already rejects a bool cost pre-coercion
(#108); this closes its direct-construction sibling". `embedder_name` was the
sibling nobody closed.

Two rows are silent, and they are why this is a guard rather than six
tracebacks. `embedder_name=""` constructs, renders an **empty embedder column**
into the markdown the README publishes, and writes a result file that nothing
complains about until it is reloaded. And a *string* `recall_at_k` key
round-trips into an `int` key, so
`from_dict(r.to_dict()).recall_at_k != r.recall_at_k` with no error anywhere —
which is why the round-trip assertions compare the value rather than the absence
of an exception.

Dict keys turned out to be a genuinely separate axis. Every container guard in
the class loops `for k, v in ...items()` and tests only `v`. `to_dict` writes
`{str(k): v}` and the loader parses it back canonically, so a non-int key writes
a file the loader refuses.

**My own structural test caught me half-sharing.** I added the shared predicate
to `__post_init__` and left `from_dict`'s inline spelling in place — so there
were still two spellings of the rule. The AST arm asserting *exactly two
callers* went red at one. A count assertion on the callers of a shared predicate
catches a partial adoption, which is what a "one definition" fix actually fails
as.

**And the gotcha that nearly cost real accuracy.** The over-broad arm came back
green on all 873 tests. A stale `__pycache__` was serving the previous bytecode.
A false green is the dangerous direction: it would have let me call the
`if self.recall_at_k:` guard redundant and delete it, breaking #83's empty-recall
case. Re-measured with an explicit cache clear immediately before pytest, it is
one red — the `#83` control row — and on the full suite it breaks collection,
because a sibling test module builds such a result at import time. This is the
second time today; a shell *function* for the clear was not enough, it has to be
inlined every time.

**Why this was prioritized.** The priority tier was already worked this run, and
this repo's only open issue is a JT-gated decision-revisit.

**Open questions / blockers:** none. Deliberately not swept in:
`embed_latency_ms` keys. `to_dict` does `dict(...)` with no stringification and
the field is already `dict[str, float]`, so there is no write/read asymmetry to
close — a rule there would be new strictness rather than parity.

## 2026-09-11 — the documented regen command deleted the disclosure, and the suite stayed green (#145, D-011)

**What got done.** `docs/benchmarks.md` opens by telling the operator the file "is
**regenerated** by `emb-shootout sweep aggregate`" and "Don't hand-edit". I ran that
command. The file went from 44 lines to 3. It deleted the `## Current results`
framing, the interpretation paragraph, the whole `## Reproducing` section, the
apples-to-apples note, and the sentence "Per the no-fabricated-benchmarks rule, this
README does not carry placeholder numbers for those providers" — which is this
portfolio's first quality rule, written down in the one file where the numbers live.

And all 873 tests passed. `test_benchmarks_md_snapshot.py` locks the artifact by
*containment*: the aggregator's table must be **in** the file. A file truncated *to*
the table still contains the table. A containment lock cannot see a deletion, and a
green suite is exactly why an operator would have believed the regeneration had gone
fine. That is worse than having no lock at all. So both halves moved: D-011 gives the
generator a marked region instead of the whole file, and a new module adds an
*equality* lock plus a test that runs the documented command and checks the prose
survives.

**The second half was a number.** `_latency_cell` formats at one decimal place, so a
measured 0.0135 ms and 0.0171 ms both rendered `0.0` — identical to a genuine zero.
`#127` had already given this column an em dash for an *absent* measurement, and its
reasoning was about the observable: "`0.0` is the best possible value… a default
landing at an extreme of a comparison does not abstain, it ranks." That argument never
depended on how the `0.0` arrived; `#127` closed the default path and left the
rounding path, which reaches the same cell. Both of the committed result's query
latencies sat in that band, so the published table said `0.0 | 0.0` while the README
quoted the honest `0.017 ms` for the same measurement — two published surfaces
disagreeing, with the lock watching the one that happened to be right.

**Three corrections worth recording, two of them mine.** I filed the issue claiming
nothing in the suite compared the committed file to the generator's output. That was
wrong — the containment lock was right there, and I had missed it. Corrected the issue
body and commented; the corrected finding is sharper, because a lock that *permits*
the defect is a better story than an absent one. Then my first precision fix applied
significant figures unconditionally and turned `0.5` into `0.50` — churn in a band
that never collided, which also falsified a sentence I had already written into the
docstring. The test I had built from `#127`'s own worked values caught it, and the rule
now widens only when the narrow form would round a non-zero value to zero. And one
correction was in a test rather than the code: I asserted round-trip fidelity at every
magnitude, which fails on `0.17` rendering `0.2` — correctly, because that is the
column's declared precision. Two claims, two scopes.

**Why this was prioritized.** `embedding-model-shootout`'s only open issue is a
JT-gated decision-revisit, so the work came from hunting, and "run the command the
artifact documents" is the method that has now paid in three repos tonight.

**Open questions / blockers:** none. `results/hash.json`'s own provenance is
deliberately untouched — #115 is that the corpus is not reproducible across Python
versions, so a committed-result-versus-fresh-sweep lock would be an assertion about
the host. The absence of that lock is correct until #115 is decided.

## 2026-09-22 — Issue #147: the fourth cell in the same row
**Duration:** see the issue's plan/close comment timestamps · **Branch:** `session/2026-09-22-0820-issue-147`

#145 gave the three latency columns a significant-figures renderer, and its
docstring states the argument in full. Reading it again, neither load-bearing
sentence mentions latency: "a *present* measurement smaller than half of
`10**-places` reaches the identical cell by ARITHMETIC", and (quoting #127)
"`0.0` is the *best possible value* […] a default landing at an extreme of a
comparison does not abstain, it ranks". Both are about a number at the good end
of a comparison. Cheapest is the good end of a cost column — the axis D-008
makes the Pareto frontier's x-axis — and the cost cell sat one line below the
three that were fixed, in the same f-string, still going through a bare `:.3f`.

Measured: a genuinely free local embedder, a real $0.0001/1M price and a real
$0.0004/1M price all rendered `$0.000`. Three distinct costs, one cell, at the
cheapest possible value.

What made it easy to scope was the sibling artifact. `aggregate_json` published
`[0.0, 0.0001, 0.0004]` exactly and the Pareto frontier ordered them correctly,
so the computation was always right and only the published table collapsed. And
`aggregate_json`'s own docstring promises a consumer can "cross-check the two
formats line-by-line", which for this column they could not. When a repo ships
two parallel renderings of one dataset, diffing them localises the defect to a
layer for free.

The design decision worth recording is the genuine zero. A self-hosted embedder
that costs nothing is a *real measurement*, not an absence, so it must keep
rendering `$0.000`; rendering it as `$0.0001` would fabricate a price, which is
the one rule this repo exists to keep. The rule keys off the value being small,
never off it being falsy — the same distinction `llm-cost-optimizer` D-018/D-019
drew for abstention — and the neighbour that drops that clause goes six arms
red.

#145 also predicted its own wrong neighbour in prose: "a wider fixed `places`
MOVES the collision band instead of removing it". I built that exact neighbour
and it goes nine arms red, including every byte-identical ordinary-price arm.
When a docstring names the neighbour it rejected, build that neighbour — the
prose hands you the falsification for free.

I generalised into one `_format_no_fabricated_zero` with `_format_latency` left
as a thin named wrapper, so no pre-existing test had to change and each call site
still reads as what it renders.

Two mistakes worth keeping. I retyped a rendered float again — wrote `"0.014"`
for `_format_latency(0.0135)` from the docstring's prose when the true render is
`"0.013"`, because the binary double sits just below the midpoint. That is the
second time today. And my artifact-stability check briefly looked like a
regression: writing the aggregate to a fresh `/tmp` path produces table-only
output, because the aggregator *inserts between markers* in an existing file —
which is D-011's own finding. Regenerate into the committed path and `git diff`
it.

Suite 894 → 910, no pre-existing tests modified, `docs/benchmarks.md`
byte-identical. No decision recorded on purpose: this applies D-011's rule to the
column it stopped one line short of.

**Open questions:** none.

## 2026-09-23 — Issue #149: the quality columns were still a bare `.3f`
**Duration:** ~9 min (measured) · **Branch:** session/2026-09-23-0755-issue-149

- #145 gave the latency columns a significant-figures renderer and #147 gave the cost column the same one, saying in its docstring that "#145 wrote the argument for latency and it was never about latency". Four columns on the same row were still a bare `.3f`: one `recall@k` cell per `k`, and `NDCG@10`.
- Measured: a sweep that found the gold document for one query in four thousand — recall `0.00025`, nDCG `7.23e-05` — published a row byte-identical to the one that found nothing, while `aggregate_json` carried the true values. That is the promise `aggregate_json`'s own docstring makes, that a consumer can cross-check the two formats line-by-line.
- Routed both through the shared `_format_no_fabricated_zero`, keeping #127's three-way split (absent → em dash, genuine zero → narrow, small measurement → widened). The documented regen command leaves `docs/benchmarks.md` byte-identical.

**Why this work, this session:** the freshest diff in the repo was #147, and its own docstring argued the rule was general while applying it to one more column.

**Open questions / blockers:** none. The half of #145's argument about extreme defaults does *not* transfer here — `0.000` is the worst value on these columns, so truncation understates rather than flatters — and that distinction is written into the new docstring rather than inherited.

**Next session:** the aggregate table's renderers are now uniform across all eight numeric columns; the remaining unread surface here is `validate.py` and `corpus.py`.

---

### 2026-09-25 — #151: the fix said the name is not a key, then used it as one

`plot.py` carries a comment, left by #69, explaining that two results can share
an embedder name — the same provider run twice produces two files with the same
name — and that frontier membership must therefore be matched by object
identity. Eleven lines below it, every point on the chart is labelled with
exactly that name. So two runs of one provider drew two points, correctly
coloured red and grey, both reading `openai-3-small`, under a title announcing
that `openai-3-small` dominates every other model.

The fix leaves unique names completely alone and decorates only the collision.
That sparseness is the difference from the very similar fix shipped in
`llm-cost-optimizer` earlier tonight, where every label is widened together —
numbers at mixed precision read as mixed quantities, but an unadorned name is
unambiguous, and decorating everything would churn every chart this repo has
ever produced.

The suffix is the result's position in the sequence, so you can get gaps: `a #1`
and `a #3`. A per-name counter would read better and point at nothing; the
position maps to the third file in the sorted directory, which is something you
can actually open.

Two testing lessons carried forward. Charts in a repo where matplotlib is an
optional extra can be tested by injecting a fake module — and here that matters
more than usual, since this render path has no CI coverage and the docstring
right above the bug says that is how the last caption bug survived. And a
population rule has to exempt its helper by slicing the function out by
position, not by matching the text of its lines: both of my neighbour probes
tripped the text-keyed version for no real reason.

## 2026-09-28 — Issue #153: a string is a sequence of strings
**Duration:** ~9 min · **Branch:** `session/2026-09-28-0838-issue-153`

- `SweepResult` copies its containers and then validates their elements. The
  order defeated both halves: `list("a note")` splats into one entry per
  character, every one of them a `str`, so the element loop inspected the
  splatted list and passed. One operator note became thirty-six, and they reached
  the committed results JSON and round-tripped back unchanged.
- The sharp site is `run_sweep`, because it is type-clean — its parameter is
  `Sequence[str]` and a `str` satisfies that, so a type checker flags the other
  spelling and says nothing about this one.
- The population walk found a fourth site nobody had named: `validate_k_values`
  accepted a byte string outright, because its elements index to ints and a valid
  k came out.

**Why this work, this session:** carried across from `chunking-strategies-lab#200`,
worked earlier tonight, which hit the same fork and went the other way.

**Open questions / blockers:** none.

**Next session:** this repo's only other open issue is a JT-gated decision-revisit.

## 2026-09-30 — Issue #155: rows in one table share a query set (D-014)
**Duration:** ~5 min · **Branch:** session/2026-09-30-0819-issue-155

- `docs/benchmarks.md`'s reproduce command (and the demo's printed next step) ran 200 unseeded queries beside the committed 50-query / seed-42 baseline, under a sentence saying rows are comparable by construction. Nothing constructed it. The aggregator now refuses rows that disagree on `n_queries` or `n_corpus`, and every documented command is pinned to the baseline's flags.

**Why this work, this session:** found by running the documented commands against each other.

**Open questions / blockers:** #156 (record the seed and a corpus fingerprint) is the remaining gap.

**Next session:** #156 if wanted.

## 2026-09-30 — Issue #158: install hints name a distribution that exists
**Duration:** ~0 min · **Branch:** session/2026-09-30-0921-issue-158

- Every provider's missing-SDK error, the README and the docs said `pip install 'emb-shootout[openai]'`, but `emb-shootout` is the console script, not the distribution, so the command failed; `all-providers` self-referenced the same wrong name. Hints now read `pip install -e '.[<extra>]'`, the extra self-references `embedding-model-shootout`, and a lock checks every hint.

**Why this work, this session:** found by the fresh-clone Quickstart audit.

**Open questions / blockers:** #157 is open here too (MEMORY conflict only).

**Next session:** the reproducibility-table finding (3.11 / 3.14 numbers) sits under #115 (Python pinning, JT-gated).

## 2026-09-30T09:42:38Z — #160: the docs called the corpus interpreter "pinned"; nothing pins it

Two README sentences and the architecture diagram said the corpus is built "on a
pinned Python version". It isn't: the package accepts any Python from 3.11, CI
runs 3.11 and 3.12, and the README's own reproducibility table shows 3.11 and 3.14
building different corpora. Whether to pin is still open as #115, and that is
JT's call, so this change doesn't make it. It only rewords the three sentences to
describe what happens today. The new test allows the word "pinned" again the
moment `requires-python` really pins one minor version, so whatever #115 decides
keeps the docs honest without anyone editing the test.

## 2026-09-30T09:47:14Z — #162: added .env.example

The portfolio handoff asks every repo for a `.env.example`; this one had none. The
README showed `OPENAI_API_KEY` in its sweep example, but the Voyage and Cohere key
variables were findable only in the provider code. The new file lists all three,
with the extra each provider needs, and a test derives the names from the source
so the file can't drift. Part of portfolio-ops#80.

## 2026-10-01 — Issue #156: a result records its query set's identity (D-015)
**Duration:** ~8 min · **Branch:** session/2026-10-01-0738-issue-156

- `sweep run` now records the seed and a sha256 fingerprint of the corpus and of the query set it scored. `sweep aggregate` refuses rows whose fingerprints disagree. Before, the same embedder at seed 42 and seed 7 (recall@5 0.520 vs 0.620) shared one table at exit 0.
- The fields are optional and omitted when absent, so older result files, including the committed baseline, round-trip byte-identically. 26 new arms; nine revert probes are all red.

**Why this work, this session:** the one non-gated open issue in this repo, split out of #155 on purpose.

**Open questions / blockers:** `results/hash.json` is not regenerated, so comparisons against it stay count-only until #115 (JT-gated) is decided.

**Next session:** regenerate the baseline together with the #115 decision.

## 2026-10-01T08:58Z — #165: atomic writes keep normal file permissions

`atomic_write_text` created its temp file with `NamedTemporaryFile`, which is
always 0600, and the rename carried that mode onto the target. Every corpus
JSONL and every `--out` report came out owner-only, and rewriting an existing
0644 file made it 0600. The temp file is now opened 0o666 so the umask applies,
and an existing file's mode is copied over before the rename. The temp-name cap,
surrogate-path handling, fsync and cleanup are unchanged. 17 new tests cover
new-file modes under three umasks, overwrites at 0644/0600/0640, `write_jsonl`
and `corpus validate --out`. The revert probe on main's helper gives 13 red.
Part of portfolio-ops#81.

## 2026-10-01 — Issue #167: the Pareto plot refuses incomparable rows, as aggregate does
**Duration:** ~10 min · **Branch:** session/2026-10-01-0935-issue-plot

- `sweep plot` drew a frontier, titled "X dominates every other model", over recall@5 from 5 queries beside recall@5 from 200. `sweep aggregate` refused those same rows at exit 2. D-014's check reached the two aggregators it named but not the frontier. `pareto_frontier` now calls it first, the check runs before matplotlib is imported, and the CLI exits 2 with no image written. 7 tests; both revert probes are red. The ordering arm needed a simulated missing matplotlib before it went red.

**Why this work, this session:** found by this run's third hunt wave.

**Open questions / blockers:** none. Merge after #164 and #166; #164's fingerprints then reach the plot too.

**Next session:** a lone-surrogate `embedder_name` crashes the markdown aggregate and the plot; whitespace-only names render blank cells.

## 2026-10-02 — build_corpus and every provider's embed refuse a bare string (#169)

`build_corpus("json")` iterated `j`, `s`, `o`, `n`. Each failed to import and
was skipped by design, so the corpus came back empty with no error.
`embed("hello world")` returned 11 one-character vectors, and on the three API
providers that is a billed request per character batch. One helper now runs
first in all six `embed` methods, before the instance is touched, and at the
`build_corpus` call. `build_corpus` was a generator function, so a check in its
body would not have run until iteration began; it now returns a private
generator instead. A population test walks the providers package and checks
every `embed` on an instance built without `__init__`, so it works without the
optional extras installed. 40 new tests. One process note: on this issue I
wrote the code before posting the plan comment, and said so on the issue.
Separately, two default corpus walks in one process can differ, because
importing a package's submodules adds attributes the second walk then finds.
That was already the case before this change; it is in #115's territory.

## 2026-10-02 — the test session fails if any test rewrites a committed file (portfolio-ops#79)

Ported from python-async-llm-pipelines#115, where a test overwrote a committed
artifact on every CI run. The overwrite only happened on Linux, so nobody
noticed. `tests/_committed_files_guard.py` records a hash of every git-tracked
file when the session starts and fails the session if any changed or
disappeared. It covers every tracked file, not only `docs/`, because committed
outputs live in different places in each repo and no current test writes any of
them. A self-test runs a real inner pytest session in a throwaway git repo
using the same guard file. A test that writes a tracked file fails that
session, a test that deletes one fails it, and a test that writes only under
`tmp_path` passes. Checked here by running a throwaway test that appended to
`README.md`: the session failed and named the file.

## 2026-10-02 — corpus build says which modules it skipped (#172)

`build_corpus` skips modules that can't be imported on purpose, since which
optional standard-library modules exist depends on the Python version. Its
docstring promised that the CLI reports the skipped ones, but the CLI never
did, so a typo like `--module csvv` disappeared without a trace. The summary
JSON now lists `modules_skipped`, and each skipped module is named on stderr.
The exit code is unchanged. 3 new tests.

## 2026-10-02 — the hash embedder no longer maps every one-word text to one vector (#174)

The same defect fixed in prompt-regression-suite today: the hermetic hash
embedder builds word pairs, so every one-word text got the same fallback vector,
and "json" vs "asyncio" scored a perfect 1.0. Short texts are now embedded as
themselves. No committed number changes, because no committed corpus chunk is a
single word. 4 new tests.

## 2026-10-02 — Issue #176: `corpus validate` refuses a lone surrogate
**Duration:** ~12 min · **Branch:** fix/176-validate-lone-surrogate · **PR:** #177

- The pre-flight said "ok" to a corpus that `sweep run` then crashed on. A lone surrogate loads from JSON but cannot be UTF-8 encoded, and the run's corpus fingerprint encodes it only after every chunk has been embedded. There are two new finding codes, `unencodable_chunk_id` and `unencodable_text`, using the same rule as chunking-strategies-lab#216. 7 tests, including an end-to-end validate-then-sweep arm. Reverting the check turns 6 tests red.

**Why this work, this session:** found by the run's writer/reader-parity hunt as the unported sibling of csl#216 and leh#217.

**Open questions / blockers:** none.

**Next session:** the surrogate `embedder_name` (results rows, not corpus rows) noted on 10-01 is still unfiled.

## 2026-10-05 — a near-perfect score no longer prints as perfect (#178)

An earlier fix (#149) stopped tiny recall and NDCG scores from printing as
`0.000`. Its reasoning only looked at that end of the range. At the other end,
three-decimal rounding turned 0.9995 (one missed query in 2,000) into `1.000`,
identical to a perfect score. Such values are now printed with enough decimals
to tell them apart, while a genuine 1.0 still prints `1.000`. The one-line
summary that `sweep run` prints used plain rounding at both ends and now uses
the same rule. The committed benchmark table is unchanged.

## 2026-10-05 — the regenerated benchmark page doesn't quote a stale number (#180)

`docs/benchmarks.md` regenerates its table and keeps the surrounding text. One
sentence quoted the table's recall@5, so regenerating from any other results
left the old number under a new table. The sentence now refers to the table,
and a test fails if the kept text quotes one of the table's numbers again.

## 2026-10-05 — the corpus build gives the same corpus every time (#182)

The docs promise the same corpus from the same Python version. In practice
every build differed, because 51 function signatures included memory
addresses from their default values. So two providers swept on separately
built corpora couldn't be compared. The addresses are now stripped, and three
builds under different hash seeds are identical. The committed results weren't
re-measured; that belongs with the open cross-version question (#115).

## 2026-10-06 — the demo runs this checkout's code on a known Python (#184)

Every stage of the demo script ran the `emb-shootout` command from the
shell's PATH. With the repo's virtualenv present but not activated it failed
immediately, and with some other install on the PATH it would record that
install's code on its Python, which for this repo changes the corpus itself.
The script now picks the repo's own interpreter, as the sibling repos' demo
scripts do, and runs the package as a module. Its closing line also said "four
surfaces" after running three; it now says three.

## 2026-10-07 — Nomic and Cohere embed queries as queries (#186, D-016)

Both providers have separate modes for documents and for search queries, but
the benchmark sent queries in document mode, which would skew their results
in the comparison. Providers can now offer an optional query method, which the
benchmark uses for queries (decision D-016). Also filed for JT: about three
quarters of the corpus is duplicated docstrings (Python's `int` docstring
appears 1,700 times), which caps every provider's recall, and fixing it
changes every published number.
## 2026-10-07 — the sweep refuses a corrupt corpus before paying to embed it (#189)

The corpus validator rejected text containing an unencodable character, but the
loader the sweep actually uses didn't, so a paid embedding provider would embed
the whole corpus and then crash. Both now share one check, and the sweep stops
at load time with the line number.

## 2026-10-08 — a result's embedder name must be something the table can show (#191)

Result files already refused an empty embedder name, because it published a
blank row label. A name of only spaces published the same blank label, and a
name containing a broken (lone surrogate) character, which a hand-edited JSON
file can carry, crashed `sweep aggregate` and `sweep plot` with a raw
traceback. Both are now refused when the file is loaded, with a clear message
and exit code 2.

## 2026-10-08 — the JSON aggregate no longer overwrites the benchmarks page (#193)

`sweep aggregate` writes to `docs/benchmarks.md` unless you pass `--out`, and
#145 made the markdown output replace only the generated table so the
page's text survives. The JSON output skipped that step. Running the
documented `--format json` without `--out` replaced the whole page with JSON,
including the no-fabricated-benchmarks disclosure, and reported success. JSON
is now refused (exit 2, file untouched) for any file that has the generated
table markers. The message tells you to pass `--out <path>.json`.
## 2026-10-08 — writing to a symlinked --out updates the linked file (#195)

When `--out` was a symlink, the atomic writer replaced the link with a
plain file and left the file it pointed at unchanged. It now writes
through the link, the way a plain write does, and keeps that file's
permissions. Same fix as python-async-llm-pipelines #157.

## 2026-10-08 — the reproducers accept a provider that loses (#197)

The notebook and its script twin both ended by asserting that every committed
result is on the Pareto frontier. That holds only while the hash baseline is
the sole result. The README says the notebook absorbs real-provider results
unchanged, but the first dominated provider (one that costs more and recalls
less than another) would have failed both reproducers and the CI test that
runs the script. The check now passes for any valid set of results and prints
which ones were dominated. A new test keeps that check identical in the
notebook and the script. The script's docstring had pointed to a sync test
that never existed.

## 2026-10-09 — A bad output path is refused before the paid sweep, not after (#200)

`sweep run` embeds the whole corpus and every query, which costs money with a
paid provider, and only then writes the result. If the output path could not
be written (for example, it was an existing folder), all of that work was
thrown away. The command now checks the output path first, the same way the
real write would, and refuses before anything is sent to the provider.

## 2026-10-09 — A provider that cannot start is a clean error (#202)

`sweep run --provider openai` (or voyage, cohere, bge, nomic) without that
provider's optional package installed, or without its API key, crashed with a
traceback and exit 1. It now prints one line naming the provider and what is
missing, and exits 2 like the command's other setup errors.

## 2026-10-12 — Over-nested or over-long JSON is reported, not a crash (#204)

A corpus or results file with extremely deep nesting, or an integer thousands
of digits long, crashed every reader with a raw Python error at exit code 1.
For `corpus validate`, that is the code that means "found problems", and it
printed no problem and stopped checking. All four readers now go through one
helper that reports these as malformed JSON, as the eval harness already does.
It was checked on Python 3.11, which CI uses and where the nesting case
actually fails.

## 2026-10-12 — Result files must hold real numbers (#206)

When loading a benchmark result file, counts and scores were converted with
Python's very forgiving number converters. So a hand-edited `49.99` became 49,
`"5_0"` became 50, Arabic-Indic digits were accepted, and those altered
numbers were published. An infinite value crashed the command outright. Each
field must now be a real JSON number of the right kind, or the file is
rejected with a message naming the field. The committed results are
unaffected.

## 2026-10-13 — A number too big for a float is rejected, not a crash (#208)

Yesterday's fix (#206) required result-file numbers to be real JSON numbers. It
refused an infinite value written as `Infinity` or `1e999`. The same
out-of-range value written as a plain integer (a 1 followed by 400 zeros) still
passed, because Python reads it as an ordinary whole number. Converting it to a
decimal then crashed `sweep aggregate` and `sweep plot` with exit 1. Building a
result directly in code crashed the same way.

There is now one shared check that answers "not finite" for such a number
instead of crashing. The file is rejected with a message naming the field, and
the exit code is 2. Numbers that do fit, however large, load as before.

## 2026-10-13 — The scorer checks its own ids (#210)

#117 stopped `sweep run` from benchmarking a corpus with a repeated chunk id,
but it did that in the CLI's file reader. The function that does the scoring,
`run_sweep`, is public and still accepted a repeated id, which credits a
retrieval of the wrong text. Measured: recall@1 went from 0.5 to 1.0. It also
accepted a query whose answer chunk is not in the corpus at all, a guaranteed
miss that lowers every metric without any error. `run_sweep` now refuses both
before it embeds anything, so a paid provider is never billed for a sweep that
measures nothing. The CLI path and the committed results are unaffected.

## 2026-10-14 — The scorer refuses an unencodable character before it embeds (#212)

#189 made `sweep run` reject a corpus file containing a lone surrogate, a
character that cannot be written as UTF-8. That check is in the CLI's file
reader. Yesterday's #210 made `run_sweep` check its own inputs before embedding,
but only for repeated and missing ids. A library caller passing such a character
in a chunk, a query's text or a query id still had every text embedded, and
billed by a paid provider, before the sweep crashed while fingerprinting. The
query fields were never checked anywhere. `run_sweep` now applies the same rule
before it embeds anything and names the field and position. The CLI path and the
committed results are unaffected.

## 2026-10-14 — The Pareto plot shows a model name as typed (#214)

matplotlib treats any text that contains a pair of `$` signs as a math
formula. The plot passed each model's name to it unchanged, so a name like
`tier $0.02$ small` was redrawn as math, with the `$` signs gone. A name like
`cost $\frac$ model` made `sweep plot` fail with a cryptic parser message,
even though `sweep aggregate` accepted the same result file. Point labels and
the automatic title, which quotes a name, are now drawn as plain text. A
`--title` the operator supplies still allows math. GitHub also renders `$…$`
as math inside the benchmarks table. That was left alone and is noted on the
issue.

## 2026-10-14 — install hints that work as printed (#216)

The "matplotlib missing" error told the operator to
`pip install 'embedding-model-shootout[plot]'`, but the project isn't on PyPI
(404). The demo script's closing hint printed `pip install -e .[openai]` without
quotes, which zsh rejects as a glob. Both now say `pip install -e '.[extra]'`.
A new test fails if any tracked file tells the reader to install this project's
name from an index, or leaves a `.[extra]` unquoted.

## 2026-10-15 — The scorer checks what it will record before it embeds (#218)

#210 and #212 made `run_sweep` check the corpus and queries before embedding
anything. Its other inputs, the `notes` and `query_seed` arguments and the
embedder's name, dimension and price, were still only checked when the result
was built at the very end. A bad value was refused correctly, but only after a
paid provider had embedded every text. `run_sweep` now runs the result's own
checks first, so the messages are unchanged and nothing is embedded. The CLI
path and the committed results are unaffected.

## 2026-10-15 — The plot flags decide the file format (#220)

`sweep plot` let matplotlib guess each file's format from its extension, so the
`--out-png` and `--out-svg` flags didn't control the format. `--out-svg pareto`
wrote a PNG to `pareto.png`, and the summary pointed at a `pareto` file that
did not exist. `--out-png chart.svg` wrote an SVG. Each flag now writes its own
format at exactly the path given. A path whose extension names a different
format is refused with exit 2 before anything is drawn. The committed
`docs/pareto.png` and `docs/pareto.svg` are unaffected.

## 2026-10-15 — Latency keys must be strings so a result reloads as written (#222)

#143 made `SweepResult` refuse a non-integer `recall_at_k` key, so that a saved
result always reloads as the same result. It did not apply the same check to
`embed_latency_ms`. The reason it gave was that the field is "already
`dict[str, float]`". That is only the type annotation, and nothing enforced it.
A latency key of `1`, `None` or `True` was accepted and written by `json.dumps`
as `"1"`, `"null"` or `"true"`, so the reloaded result differed from the one
that was saved, with no error. A tuple key made the writer itself crash.
`__post_init__` now refuses any non-string latency key and names the field.
Which key names may appear is unchanged, because a missing latency is shown as
an absent cell by design. `sweep run` always wrote string keys, so the committed
results are unaffected.

## 2026-10-15 — A negative zero no longer publishes as a negative price (#224)

Python has a `-0.0` that compares equal to `0.0`, so it passes every "must be
at least zero" check. A hand-edited result file with a cost of `-0.0` was
accepted, but the benchmarks table printed it as `$-0.000`, a negative price
next to the baseline's `$0.000`. The same thing happened to recall, NDCG and
latency cells. The shared cell formatter now prints any zero as a plain zero.
The stored number and the JSON aggregate are unchanged.

## 2026-10-16 — Cosine similarity works for embeddings at any scale (#226)

Cosine similarity shouldn't care how large the numbers in an embedding are,
but the implementation overflowed for very large values and underflowed for
very small ones. A custom embedder producing such vectors got chance-level
scores. Each vector is now rescaled by a power of two before the arithmetic.
That rescaling is exact, so ordinary embeddings get exactly the same
similarities as before, and the committed benchmark results regenerate
unchanged.

## 2026-10-16 — The plot command refuses one file for both formats, or an empty path (#228)

`sweep plot` checked each output path on its own. Giving the same path to
`--out-png` and `--out-svg` saved the PNG, overwrote it with the SVG, and then
reported both. An empty path was silently skipped, so nothing was written and
the command still succeeded. Both are now refused with exit code 2 before
anything is written.

## 2026-10-19 — An output path can no longer overwrite one of the command's own inputs (#230)

`sweep aggregate` writes its output wherever `--out` points, even inside the
results directory it reads from. `--out results/hash.json` swapped a measured
result for the markdown table. `--format json --out results/aggregate.json`,
which is the `<path>.json` that #193's error message recommends, left behind a
file that the next `aggregate` or `plot` rejected as a malformed result.
`sweep run --out` with the corpus path overwrote the corpus with the result,
and `corpus validate --out` with the corpus path overwrote it with the summary.
All of these exited 0. They now exit 2 before anything is written. The same
change makes `corpus validate --out ''` exit 2 instead of quietly printing to
stdout. A normal `sweep run --out results/<provider>.json` that replaces an
earlier run is still allowed.

## 2026-10-19 — The plot summary names frontier runs the way the chart does (#232)

When one provider has two runs, the chart labels the points `name #1` and
`name #2` (#151). The JSON summary that `sweep plot` prints still listed the
frontier by bare name, which matched both points, so a CI job reading it had no
way to tell which run was on the frontier. The summary now uses the chart's
labels and matches points by identity. Output for result sets without duplicate
names is unchanged.

## 2026-10-19 — The plot command checks both outputs before writing either (#234)

`sweep plot` wrote the PNG first and the SVG second. If the SVG path couldn't
be written, for example because its parent folder was actually a file, the
command reported failure with exit code 2 after it had already replaced the
PNG. The previous chart was gone. Both paths now go through the same
writability check `sweep run` uses (#200) before anything is rendered, so a bad
path leaves both files as they were.

## 2026-10-19 — `run_sweep` refuses a non-string id or text before embedding (#236)

A library caller who passed `run_sweep` a chunk id, text, or query id that was
not a string (for example integer database keys on some rows) got through every
pre-embed check. #212's surrogate check skipped such values on the grounds that
mypy would flag them. With mixed integer and string ids, every text was embedded
and the sweep then crashed with a raw `TypeError` in the fingerprint. A bytes
query text failed only after the whole corpus had been embedded. An integer
query id returned a result fingerprinted with JSON numbers. All of these now
raise a `ValueError` naming the field and index before any text is embedded,
which matches how #218 already treats `notes=[1]` and `query_seed="7"`.

## 2026-10-20 — `run_sweep` refuses an empty id or text before embedding (#238)

#236 made `run_sweep` refuse an id or text that was not a string, but an empty
string still got through, even though both corpus file readers refuse it. An
empty query "found" an empty chunk with perfect recall. With a provider that
rejects empty input, as OpenAI's API does, a 1000-chunk sweep whose last query
was empty paid for 1049 embeddings before failing with a `RuntimeError`. Empty
chunk ids, chunk texts, query ids, query texts, and expected chunk ids now raise
a `ValueError` ("... must not be empty", the readers' wording) before anything
is embedded. Whitespace-only values are still accepted, because the readers
accept them too.

## 2026-10-20 — Chart labels stay unique and an invisible name is refused (#239)

`disambiguated_labels` added each colliding name's file position as a suffix,
and a name can already end in that suffix. `["m #2", "m", "m"]` labelled two
runs `m #2`, which is the #151 harm again. Every input name is now reserved,
and a suffixed label that would equal one gets the same ordinal appended again
(`m #2 #2`). The last suffix is still the file position, and names that appear
only once are unchanged. Separately, #191 refused whitespace-only
`embedder_name`s but let through names made only of invisible characters, such
as a zero-width space or a Hangul filler, and those printed a blank table
cell. A name now needs at least one visible character, and the same check runs
at both `SweepResult` entry points.

## 2026-10-21 — `run_sweep` refuses a generator and the last blank names (#243, #244)

`run_sweep` documented `corpus` and `queries` as sequences, but only `notes`
and `k_values` actually went through the sequence check. A generator was used
up by the first validation pass, so every later check saw nothing. A generator
of queries embedded the whole corpus, which is billed on a paid provider, and
then crashed with a raw `TypeError`. A generator corpus failed with a misleading
"not in the corpus" message. Both arguments are now checked first, and a
generator or set is refused by type before anything is embedded. Separately,
#239's blank-name check missed U+2800 (the empty braille cell) and names made
only of combining accents, and both printed an empty-looking table cell. They
are now refused. An accent on a visible letter is still a valid name.

## 2026-10-22 — `sweep plot` refuses to write a chart over its own inputs (#242)

#230 stopped `sweep aggregate` from writing its output over a result file, but
`sweep plot` reads the same `results/*.json` glob and never got that check.
`--out-png results/.json` passed the suffix check because a dotfile has no
suffix, and the PNG it wrote made the next aggregate fail with "malformed
result JSON". `--out-svg results/latest`, where `latest` was a symlink to a
result, replaced that measured result with SVG. Both exited 0. Aggregate's
check is now one shared helper, and both chart outputs go through it before
anything is read or written. The command exits 2 and writes nothing. Writing a
chart outside the results directory, or under a non-`.json` name inside it,
still works.

## 2026-10-22 — a failed `sweep plot` write no longer truncates the committed chart (#245)

`sweep plot` saved each chart directly onto its destination, so a write that
failed partway left a truncated file in place of the previous chart. With
file writes capped at 4 KB, a copy of `docs/pareto.png` went from 58336 bytes
to 4096. Charts are now rendered into memory and written through a new
`atomic_write_bytes`, which shares `atomic_write_text`'s temp-file-then-rename
code. The same failed write now exits 2 and leaves the old chart
byte-identical, with no temp file behind. A normal run writes the same bytes as
before.

## 2026-10-22 — a case-variant `--results-dir` spelling no longer bypasses the own-input check (#250)

The #230/#242 check decided whether an output would land in the results
directory by comparing resolved paths as strings, and `resolve()` keeps the
operator's case. On macOS's default case-insensitive filesystem,
`sweep plot --results-dir res --out-png RES/.json` wrote the PNG into
`res/.json` at exit 0, and the next aggregate failed. `sweep aggregate --out
RES/agg.json` did the same thing. The parent directory is now also compared by
filesystem identity, so both commands exit 2 and write nothing. Case-variant
tests run only on case-insensitive filesystems; the exact-spelling controls run
everywhere.

## 2026-10-22 — `sweep plot` charts change together; `--out` preflight sees an immutable target (#251)

#245 made each chart write atomic, but still wrote the PNG and SVG one after
the other. On a nearly full disk image the SVG write failed after the PNG had
already been replaced, so the command exited 2 with the two charts showing
different results, and the error didn't say which file failed. Both charts are
now written to temp files first and renamed only once both are written. The
same disk-full now leaves both old charts in place, and the error names the SVG.
Separately, the `sweep run --out` preflight (#200) passed a file flagged
immutable with `chflags uchg`, so the whole sweep ran before the final rename
failed. The preflight now refuses immutable or append-only targets, and another
user's file in a sticky directory, before anything is embedded. Linux
`chattr +i` is still only caught by the write itself.

## 2026-10-23 — a name carrying the table marker no longer grows `docs/benchmarks.md` (#254)

`sweep aggregate` wrote `embedder_name` verbatim into its table cell. When a
name contained the end marker `<!-- emb-shootout:table:end -->`, the next run
took that copy as the end of the generated region. Three runs took a 53-line
copy of the file to 54, 56 and 58 lines with 2, 3 and 4 end markers, and
deleting the result file did not clean it up. The cell now escapes `&` and `<`,
which GFM renders as the same characters, so a name can't form a marker. The
same three runs now produce the same 54 lines, and removing the file restores
the committed artifact byte for byte. A file that already holds more than one
marker is refused at exit 2 and left untouched instead of growing.

## 2026-10-23 — `sweep plot` refuses a PNG/SVG pair the filesystem folds to one file (#255)

#228 refused `--out-png` and `--out-svg` naming the same file, but it only
compared resolved paths, plus identity for files that already exist. Its own
comment admitted the gap: on macOS, `--out-png chart --out-svg CHART` in a fresh
directory wrote one file at exit 0, with the SVG sitting where the PNG should
be. Once the writability preflight has created both parent directories, the
check now asks the filesystem directly. If the parents are one directory and
neither file exists, it creates the PNG path, checks whether the SVG path now
exists, and removes the probe. If it does, the pair is refused with exit 2 and
nothing is written. The issue suggested `casefold()`, but macOS also treats NFC
and NFD spellings of `café` as one file, and casefold keeps them apart.

## 2026-10-26 — `corpus build` no longer replaces a corpus with an empty file (#260)

`corpus build` wrote its output before it worked out which modules had been
skipped, and it never checked for an empty result. A build where every
`--module` was mistyped (`--module jsno`) replaced a 21831-byte corpus with a
0-byte file and exited 0. `corpus validate` calls that file empty and
`sweep run` refuses it. The build now gathers the chunks and the skipped set
first. When there are no chunks, for any reason, including a module that
imports but documents nothing, it names the skipped modules, writes nothing and
exits 2. A partial skip still writes and warns at exit 0, as #172 left it.

## 2026-10-26 — two venvs on one Python version now build the same corpus (#259)

`platform.architecture` takes `executable=sys.executable` as its default, and
the corpus wrote signature defaults verbatim. That put the venv's interpreter
path into one chunk, so two builds from different venvs had different corpus
fingerprints and `sweep aggregate` refused to combine their results. String
defaults that equal or sit under `sys.executable`, the `sys` prefixes, the
working directory or the home directory are now written as placeholders such
as `<sys.executable>`. Two venvs, run from different directories with
different HOME values, now build byte-identical corpora. A search of the whole
default corpus found no other chunk carrying a host path. The committed hash
baseline didn't need regenerating: on 3.14 the placeholder leaves recall,
NDCG and the query fingerprint unchanged, and the committed result has no
corpus fingerprint.

## 2026-10-27 — `sweep run` reports a provider that fails mid-sweep instead of crashing (#264)

#202 caught a provider that could not be built. The OpenAI client does not
check its API key until the first request, so a wrong key, a 429 or a network
reset was raised from the embed call inside `run_sweep` and escaped as a
25-line traceback at exit 1. Both provider calls, the corpus embed and each
query embed, now go through one helper. It turns any error other than a
`ValueError` into a one-line `error:` naming the provider and the side, and
`sweep run` exits 2. A failure on the query side says the corpus was already
embedded, which tells the operator it was already billed. Only the call is
wrapped, so a bug in scoring still shows its own traceback. Every registered
provider goes through these two calls, and `sweep run` is the only command that
embeds. An AST lock fails if a new call site skips the helper.

## 2026-10-27 — `sweep plot` writes the same SVG every time (#266)

Running the README's regen command twice over unchanged results gave
identical PNGs, but the SVGs differed in 37 lines. matplotlib stamps the SVG
with the current time in `<dc:date>`, and it salts every clip-path and marker
id with a random UUID unless `svg.hashsalt` is set. So every regen rewrote
`docs/pareto.svg`. The SVG is now saved with no date and a fixed salt, and two
renders are byte-identical. `docs/pareto.svg` was regenerated with the
documented command under matplotlib 3.10.9, the version it was originally drawn
with. Once the ids are normalised, the only change is the removed date line,
and the PNG did not change at all. A newer matplotlib still changes the file,
because the creator line and the layout both depend on its version.

## 2026-10-27 — the notebook builder reproduces the committed notebook (#265)

`notebooks/_build_notebook.py` is meant to be the notebook's source of truth,
but running it broke CI. Its code cells were single-quoted, so `ruff format
--check` failed. It also dropped every cell id that nbformat 4.5 requires, and
it escaped the em dashes and middle dots. The committed notebook only passed
because someone had reformatted it and added ids after generating it. The
builder now writes code the way ruff formats it, and each cell carries an
explicit id (the ids that were already committed, so nothing churned). It also
writes keys sorted and non-ASCII characters literally. Running it now leaves
the committed notebook untouched, and a test pins that byte for byte without
needing nbformat, which CI does not install.

## 2026-10-27 — the lazy-import control test no longer depends on which extras are installed (#270)

`test_a_well_formed_call_still_reaches_the_lazy_import` checks that a valid
provider configuration gets past argument validation to the lazy SDK import.
It assumed no provider extra was installed. CI installs only `.[dev]`, so it
passed there, but with the openai, voyage and cohere extras installed three
of the five arms failed. Two failed on missing-credential errors and voyage
built a client without complaint. With `sbert` installed, bge and nomic would
have downloaded model weights inside a unit test. The test now blocks each
provider's SDK module in `sys.modules`, so the import fails the same way on
every host. A lock keeps the provider-to-module map in step with the registry
and checks that each name is one the provider imports. It compares exact
import names, because a text search let `voyage` pass for `voyageai`. The
full suite is now green with those three extras installed. `sbert` was not
tested because it pulls in torch.

## 2026-10-29 — the providers docstring documents the baseline's query set (#273)

The `Production runs:` block in `emb_shootout/providers/__init__.py`, which
`help()` shows, documented a paid openai sweep without `--queries 50 --seed
42`. That run would use the default 200 queries, and `sweep aggregate` would
refuse the result beside `results/hash.json` after the whole corpus had been
embedded and billed. The #155 lock missed it because it only read README, the
benchmarks doc and the demo script. The docstring now carries the flags. The
lock finds its surfaces through `git ls-files`: every tracked markdown file
outside `MEMORY/`, everything in `docs/` and `scripts/`, and every docstring
in the package, read through `ast` so the source's escaped backslash
flattens the way a reader sees it. It now checks five commands instead of
four, and fails on the old docstring.

## 2026-10-30 — A read-only output is no longer silently overwritten (#277)

Every output the shootout writes goes through a helper that writes a
temporary file and renames it over the target, so an interrupted write
cannot leave a half-written file. A rename only needs permission on the
directory, though, so a file made read-only with `chmod 444` was rewritten
anyway by all three writers (text, bytes, and the multi-file chart writer),
and the `check_writable` preflight approved it. A plain file write refuses
in that case, and the CLI already documented a read-only path as `failed to
write` with exit 2. The helpers now check that an existing target is
writable before they start, and so does the preflight, so `sweep run --out`
refuses before embedding anything and `sweep plot` leaves both charts as
they were. New files and writable files behave as before. PR #278.

## 2026-12-01 — `--out /dev/null` works, and a named pipe stays a pipe (#279)

Every output the shootout writes goes through a helper that writes a
temporary file beside the target and renames it over. That is right for an
ordinary file and wrong for a device or a named pipe. `--out /dev/null`
failed with "Operation not permitted", because the helper tried to create
its temporary file inside `/dev`. Writing to a named pipe (FIFO) was worse:
the helper reported success, but it had replaced the pipe with an ordinary
file, and the program reading the pipe received nothing. The helpers now
look at what the target is first. If it already exists and is neither an
ordinary file nor a directory, they open it and write into it directly, the
way a plain file write does. The `check_writable` preflight answers for such
a target from its own write permission, without opening it, so a pipe with
no reader does not stall the check. The multi-file chart writer writes a
device only after every other file is staged, so a failure on another chart
still leaves the device untouched. Ordinary files, read-only files,
directories and missing targets behave as before. One thing found and not
fixed here: `sweep aggregate --out <pipe>` hangs, because that command reads
its destination for table markers before writing; filed as #281. PR #280.

## 2026-12-04 — `sweep aggregate --out <pipe>` finishes (#281)

`sweep aggregate` reads its output file before writing it, to find the
markers around the generated table so the prose around them is kept. When
the output was a named pipe, that read never returned: opening a pipe for
reading waits until something opens it for writing, and the only writer was
the command itself. On `main` the command was still running after 15
seconds in both output formats and the reader had received nothing. The
command now reads the destination only when it is an ordinary file (or a
symlink to one); a pipe, device or socket has no prose to keep and is
written straight through. After the change the same command exits 0 and the
reader gets the table (365 bytes as markdown, 381 as JSON). Ordinary files
are handled exactly as before. I also ran every other command that writes an
output (`corpus build`, `corpus validate`, `sweep run`, `sweep plot`)
against a pipe and against `/dev/null`; none of them reads its destination
and none blocked. The 17 new tests cannot hang the suite: each pipe test
runs under a subprocess or thread timeout, and with the fix removed the file
fails 8 tests in about 90 seconds and ends by itself. PR #283.

The first push of this change, on 2026-12-03, failed CI on Linux although it
passed on macOS. Two of the new tests ran the whole command with
`--out /dev/stdout`. On Linux `/dev/stdout` is a symlink into `/proc`, and
the file writer resolves it to a path that does not exist and then fails
trying to create a temp file beside it. That is a fault in the writer, which
issue #282 covers, and not in the marker read this change is about. On
2026-12-04 I changed those two tests to replace the writer with one that
prints what it is given, so they check only that the command gets as far as
writing, with the complete output. The fix itself did not change. The suite
is 1594 passed / 49 skipped on Python 3.11 and 3.12, and removing the fix
still fails 8 of the 17 tests. I could not run the changed tests against the
unfixed code on Linux, so whether they catch the hang there is unmeasured.

## 2026-12-04 — `--out /dev/stdout` under a redirect, and a socket the pre-flight approved (#282)

Two follow-ups to the device and pipe change in #280, both in
`emb_shootout/io_utils.py`. First, writing to `/dev/stdout` worked when the
command's output was piped and failed when it was redirected to a file. The
helper asks what kind of thing the destination is, and for `/dev/stdout` the
operating system answers with whatever stdout is currently connected to. Under
a redirect that is an ordinary file, so the helper tried to create its
temporary file inside `/dev/fd`, which fails (measured on macOS: exit 1 and an
empty output file). The helpers now recognise a name for one of the process's
own open descriptors (`/dev/stdout`, `/dev/stderr`, `/dev/fd/N`, the `/proc`
spellings on Linux, or a symlink to one) from the path as written, before
looking at what it points to, and write through a duplicate of that
descriptor. Nothing is reopened by name, so with `>> log` the lines already in
the log stay and the new bytes follow them. A descriptor that is closed or
read-only is refused by the pre-flight and the writers with the same error.

Second, `check_writable` passed a unix socket, and the writer then failed to
open it, after the expensive work had run. The pre-flight and all three
writers now refuse a socket with one error, and `sweep run --out <socket>`
stops before any embedding call.

The work was started by a session that was interrupted on 2026-12-03 and
finished here. Suite: 1577 passed / 49 skipped before, 1643 / 51 after, on
Python 3.11 and 3.12. With the source change reverted, 54 of the new tests
fail and 12 pass (5 controls and 7 pipe cases that already worked on macOS).
Linux was not run locally because Docker was not running; CI is the Linux
run. This repo's approach differs from the sibling fix in rag-production-kit
#445, which opens the alias by name. PR #284.

## 2026-12-09 — An output path that is a symlink loop exits 2 (#285)

On Python 3.11 and 3.12, the versions CI runs, `Path.resolve()` raises
`RuntimeError` on a symlink loop; 3.13 and later return the path. The
same-file checks in `cli.py` and `plot.py` call `resolve()` before any read or
write, so `--out <link loop>` on `corpus validate`, `sweep run`,
`sweep aggregate` and `sweep plot`, and a link-loop `*.json` in
`--results-dir`, ended in a traceback at exit 1 instead of the documented
exit 2. In `sweep plot` the CLI would also have read that `RuntimeError` as
"matplotlib is missing".

Those checks now go through `io_utils.resolve_or_absolute`, which returns the
absolute, unresolved path when the path cannot be resolved. A loop is compared
by name, and the read or write that follows reports "Too many levels of
symbolic links" through the existing exit-2 message.

The code commit was written on 2026-12-08 by a session that was interrupted;
this session verified it and shipped it. Suite: 1660 passed / 51 skipped
before, 1680 / 51 after, on Python 3.11 and 3.12. With the call sites reverted
and the helper reduced to a plain `resolve()`, 16 of the 20 new tests fail and
the 4 that pass are the named controls. The plan comment said #285 and #286
would share one PR; they were split. PR #287.

## 2026-12-09 — `--out /dev/fd/<huge number>` exits 2, and only real alias names reach a descriptor (#286)

The descriptor-alias check added for #282 read the number in `/dev/fd/<N>`
with `\d+` and a bare `int()`. A number too large for a C `int` went to
`fcntl` and came back as an `OverflowError` traceback at exit 1. `\d` and
`int()` also accept non-ASCII digits, so `--out '/dev/fd/١'`, a name that does
not exist, was written to stdout at exit 0, as was `/proc/self/fd/1` on macOS,
which has no `/proc`.

Now the pattern takes ASCII digits only. A number out of range is refused with
the same "Bad file descriptor" error a closed descriptor gets, at exit 2,
without the digits being converted. An alias counts only where its directory
exists. A leading-zero spelling (`/dev/fd/01`) counts only where the platform
has that name: macOS does, Linux does not. That last point differs from the
plan comment, which said a leading zero would never count. `sweep aggregate`
also no longer crashes when its `--out` name is too long to stat.

The work was left uncommitted by a session interrupted on 2026-12-08. This
session moved it to its own branch off `main`, made the test file stand on its
own, and shipped it. Suite: 1660 passed / 51 skipped before, 1704 / 51 after,
on Python 3.11 and 3.12. With the source reverted, 43 tests fail (39 of the 44
new ones and 4 existing `/proc` rows); the 5 new tests that pass are 4 named
controls and the leading-zero test, which is the same on macOS before and
after. Linux was not run locally; CI is the Linux run. PR #288.

## 2026-12-18 — With `--out /dev/stdout`, the status line goes to stderr (#289)

`--out /dev/stdout` has been a supported destination since #282, but `corpus
build`, `sweep run`, `sweep aggregate` and `sweep plot` still printed their
one-line status summary to stdout after the artifact. Whoever read the stream
got the artifact plus one extra line, at exit 0. Measured on `main` 34bcb3a:
`corpus validate` reported 2 findings on a corpus that `corpus build` had just
written to stdout, and the JSON from `sweep run` and `sweep aggregate --format
json` failed to parse with "Extra data".

`io_utils.names_stdout` now answers whether a destination names the stream
stdout is open on. It uses the same alias rule as the writers, so it is true
for `/dev/stdout`, `/dev/fd/1`, a symlink to either, and another descriptor
open on the same file or pipe as descriptor 1. The four commands send their
status line to stderr in that case and leave it on stdout for every other
destination. Two cases are not handled: a caller who merges stderr into
stdout still gets the status line after the artifact, and an ordinary path
that happens to be the file stdout is redirected to is not treated as stdout.

The code commit was drafted on 2026-12-16 by a session that was interrupted.
This session re-ran the reproduction and every gate, and changed one thing:
the test no longer expects exactly 20 chunks from the `json` module, because
that number depends on the interpreter. Suite: 1724 passed / 51 skipped before
(measured on Python 3.11), 1753 / 52 after on Python 3.11 and 3.12. With the two source files reverted,
19 of the 30 new tests fail on 3.11, 10 pass and 1 is skipped; the 10 that
pass are the named controls. Linux was not run locally; CI is the Linux run.
PR #291.

## 2026-12-18 — A `--results-dir` that cannot be stat'ed exits 2 (#290)

`sweep aggregate` and `sweep plot` checked `--results-dir` with a bare
`is_dir()`. Before Python 3.13 that call re-raises most errors instead of
returning False, so a `--results-dir` with a 300-character component ended in
an `OSError: File name too long` traceback at exit 1 on Python 3.11 and 3.12,
the interpreters CI runs. A directory under a parent the user may not search
did the same with `PermissionError`. A missing directory was already the
usage error at exit 2, and Python 3.14 already exits 2 for all of these.

Both commands now ask through one helper, `cli._is_dir`, which keeps the stat
inside a `try` and treats an `OSError` as "not a directory". This is how #286
handled the `is_file()` call for `--out`. Every other path argument of the CLI
was run with a 300-character name on 3.11, 3.12 and 3.14 and already exits 2,
so nothing else changed.

Suite: 1724 passed / 51 skipped before (measured on Python 3.11), 1748 / 51
after on Python 3.11 and 3.12. With `cli.py` reverted, 14 of the 24 new tests
fail on 3.11 and 3.12 and the 10 that pass are the named controls. On 3.14
only the 6 tests that make `is_dir` raise fail, because the real over-long
and unsearchable paths no longer raise there. The tests do not ask which
interpreter is running. Linux was not run locally; CI is the Linux run.
PR #292.

## 2026-12-23 — Issue #293: the CLI crashed when started with stderr closed

When a process is started with standard error closed (`2>&-`, which some cron
wrappers and daemons do), Python sets `sys.stderr` to `None`. Every diagnostic
in the CLI is a `sys.stderr.write(...)`, so the first one raised
`AttributeError` and the command exited 1 with no message. Measured on main
e529e40 with Python 3.11: `corpus build --module json --module nosuchmod_xyz
--out /dev/stdout` exits 0 with 21,826 bytes under `2>/dev/null` and exits 1
with 0 bytes under `2>&-`, because the "skipped module" warning comes before
the write. `corpus validate` on a corpus with findings lost its totals row,
`sweep plot` without matplotlib exited 1 instead of 3, and an argparse usage
error printed its usage line on stdout. With descriptor 2 free, the writer's
temp file was also opened on descriptor 2.

The fix is one context manager, `io_utils.stderr_or_discard`, around the whole
of `cli.main`, argument parsing included. While the command runs, a missing
`sys.stderr` is replaced by a stream that discards what it is given, and a
closed descriptor 2 is opened on the null device so no output file can be
given that number. Both are undone when `main` returns, so a program that
calls `cli.main` in process finds its own state unchanged. A stderr that
exists is never touched. The work was started by a session that was
interrupted on 2026-12-22; its draft left the null device on descriptor 2 for
the life of the process, and this session changed that to match the fix
already merged in llm-eval-harness for the same problem.

Suite: 1836 passed / 52 skipped on Python 3.11 and on 3.12 (the count before
the change was not measured). The 59 new tests run each command in real child
processes with descriptor 2 closed and compare stdout, output files and exit
code with the same command under `2>/dev/null`. With `cli.py` and
`io_utils.py` reverted, 44 fail and 15 pass on both interpreters; the 15 are
the 14 named controls and one test that checks the test helper really starts
a child without a stderr. Linux was not run locally; CI is the Linux run.
Closed stdout and stdin were not looked at. PR #294.
