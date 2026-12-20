# B5 `scoring-retrieval-metrics` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `task rescore RUN=…` reads a complete run, writes one scoring pass of per-question retrieval scores (hit, MRR, precision, recall at a few cutoffs), and prints the metric table with its ceilings plus latency p50/p95, tokens/s and the overflow count, with Ollama down. This reaches M1.

**Architecture:** `rag_eval/metrics.py` holds every metric definition as pure functions (stdlib only). `rag_eval/scoring.py` owns the DB side: `score_run` writes a pass (caller owns the transaction), `pass_summary` aggregates a pass's quality rows, `run_summary` computes latency and overflow from `run_results` on read, `report` formats both, `main` is the CLI. Two new tables, `scoring_passes` and `scores`, in one Alembic revision after `22b4abceba37`.

**Tech Stack:** Python 3.12, SQLAlchemy 2, Alembic, Postgres, `statistics`, pytest, pyright, go-task.

**Spec:** `docs/superpowers/specs/2026-12-20-b5-scoring-retrieval-metrics-design.md` (read it with this plan; § numbers refer to it).

## Global Constraints

- Branch `features/scoring-retrieval-metrics` (checked out), merged into `develop`.
- No new dependencies, no new `.env` keys, no Compose change. No numpy, scipy, Ragas, DeepEval: plain Python and `statistics`.
- No test calls the real Ollama (`FakeOllama` everywhere). Unit tests need no DB (unroutable `DATABASE_URL` in `tests/unit/conftest.py`).
- `metrics.py` imports only the stdlib and `rag_eval.llm.Timings`. `scoring.py` imports `rag_eval.db` only inside `main()`.
- Scoring never writes to `runs` or `run_results` and never calls a model; `main()` never calls `llm.connect()`.
- The overflow threshold is only ever `pipeline.context_overflow`; the percentile and metrics live once, in `metrics.py`.
- Metric names are made only in `metrics.retrieval_scores`: `f"{metric}@{c}"`, metrics `hit`, `mrr`, `precision`, `recall`.
- `CUTOFFS = (1, 3, 5, 10)`; a run's cutoffs are those ≤ k, plus k.
- Migration `down_revision = "22b4abceba37"`. `tests/integration/test_migrations.py` passes unchanged.
- Test basenames unique across tiers (no `__init__.py`).
- Run single tests as before: `cd backend && uv run pytest <path> -v` (integration needs `task db:up` once).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **`run_summary` on a run with no rows yet** (just queued; B7's runs list will ask). Expected: `questions = 10`, `answered = 0`, `overflow = 0`, every component `Percentiles(None, None, 0)`, `tokens_per_s is None`, no exception from an empty list. Pinned in Task 3 (`test_run_summary_of_unstarted_run`).
2. **Some rows lack a chat timing** (`eval_ms` / `prompt_eval_ms` is `None`, as embed timings always are). Expected: those rows are dropped from that component only (`n = 9`), `generate` keeps `n = 10`, tokens/s computed from the rest. Pinned in Task 3 (`test_run_summary_drops_missing_timings`).
3. **Two passes on one run.** Expected: `pass_summary(pass_id)` reads only that pass's rows (`scored = 10`, not 20). Pinned in Task 3 (`test_pass_summary_reads_one_pass`).
4. **k outside `CUTOFFS`** (e.g. `K=2`, `K=7`). Expected: names `…@2`, `max` computed from the cutoff parsed from the name: at k = 2 on the fixture precision max **0.75**, recall max **0.80666…**. Pinned in Task 3 (`test_pass_summary_k_outside_cutoffs`).
5. **A metric name without `@` in a pass** (B6's first judge metric). Expected: `pass_summary` lists it after B5's names, `max = None`; `report` prints it on its own line below the table instead of crashing on the cutoff parse. Pinned in Task 3 (`test_unscored_rows`) and Task 4 (`test_report_prints_metric_without_cutoff`).

---

### Task 1: `rag_eval/metrics.py`

**Files:**
- Create: `backend/src/rag_eval/metrics.py`
- Test: `backend/tests/unit/test_metrics.py`

**Interfaces:**
- Produces (exact signatures, §5.3):
  - `CUTOFFS: tuple[int, ...] = (1, 3, 5, 10)`
  - `cutoffs(k: int) -> list[int]`
  - `hit(ranked: Sequence[int], relevant: Collection[int], c: int) -> float`; `mrr`, `precision`, `recall` same parameters
  - `precision_max(n_relevant: int, c: int) -> float`, `recall_max(n_relevant: int, c: int) -> float`
  - `retrieval_scores(ranked: Sequence[int], relevant: Collection[int], k: int) -> dict[str, float]`
  - `percentile(values: Sequence[float], p: float) -> float | None`
  - `tokens_per_s(timings: Iterable[Timings]) -> float | None`

- [ ] **Step 1: Write the failing tests** in `test_metrics.py`. `R = [10, 20, 30, 40, 50]` as `ranked`; compare floats with `pytest.approx`.
  - `test_basic_case`: relevant `[30, 99]`: `hit(R, rel, 1) == 0`, `hit(…, 3) == 1`; `mrr(…, 1) == 0`, `mrr(…, 3) == mrr(…, 5) == 1/3`; `precision(…, 3) == 1/3`, `precision(…, 5) == 1/5`; `recall(…, 1) == 0`, `recall(…, 3) == recall(…, 5) == 1/2`.
  - `test_first_passage_relevant`: relevant `[10]`: hit, mrr, precision, recall at 1 all `== 1`; `precision(R, [10], 5) == 0.2`.
  - `test_nothing_relevant_retrieved`: relevant `[98, 99]`: every metric at 1, 3, 5 `== 0`.
  - `test_more_relevant_than_k`: relevant `[20, 40, 50, 91, 92, 93, 94, 95]`: `recall(…, 5) == 3/8`, `precision(…, 5) == 3/5`, `mrr(…, 5) == 1/2`, `hit(…, 1) == 0`; `recall_max(8, 5) == 5/8`, `precision_max(8, 5) == 1`.
  - `test_fewer_relevant_than_c`: `precision_max(1, 5) == 0.2`, `recall_max(1, 5) == 1`, `recall_max(1, 1) == 1`.
  - `test_duplicate_relevant_ids`: for each of the four metrics and c in (1, 3, 5), `[30, 30]` gives the same value as `[30]`.
  - `test_guards` (parametrized): `ValueError` for `c = 0`, `c = 6` (> `len(R)`), relevant `[]` on each of the four metrics; `precision_max(0, 5)`, `recall_max(0, 5)`, `precision_max(3, 0)`, `recall_max(3, 0)`.
  - `test_cutoffs` (parametrized): `1 → [1]`, `2 → [1, 2]`, `3 → [1, 3]`, `5 → [1, 3, 5]`, `7 → [1, 3, 5, 7]`, `10 → [1, 3, 5, 10]`, `20 → [1, 3, 5, 10, 20]`; `cutoffs(0)` raises `ValueError`.
  - `test_retrieval_scores`: `s = retrieval_scores(R, [30, 99], 5)`; `list(s) == ["hit@1", "hit@3", "hit@5", "mrr@1", "mrr@3", "mrr@5", "precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5"]`; each `s[f"{m}@{c}"] == getattr(metrics, m)(R, [30, 99], c)`.
  - `test_percentile`: `[7]` → `7` at 0.5 and 0.95; `[10, 20]` → `15` and `19.5`; `list(range(1, 21))` → `10.5` and `19.05`; the reversed 1..20 gives the same; p = 0 → min, p = 1 → max; `percentile([], 0.5) is None`; p = -0.1 and 1.1 raise `ValueError`.
  - `test_tokens_per_s`: helper `t(count, ms) = Timings(1.0, None, None, None, None, ms, count)`. `[t(10, 100.0), t(30, 200.0)]` → `1000 * 40 / 300` (≈ 133.33, not 125); adding `t(5, None)` and `t(5, 0.0)` changes nothing; `[t(5, None)]` → `None`; `[]` → `None`; `[t(10, 100.0)]` → `100.0`.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_metrics.py -v` → FAIL (`ModuleNotFoundError: No module named 'rag_eval.metrics'`).
- [ ] **Step 3: Implement `metrics.py`** per §5.3's table. One private guard shared by the four metrics (error names the bad input: `c`, `len(ranked)`, empty relevant). `percentile` by hand (sort a copy, `h = (n − 1) · p`, `lo = floor(h)`, no `lo + 1` read when `h` is whole); not `statistics.quantiles` (raises on one value on 3.12). Module docstring: one line on the definitions (precision divides by c, recall by |R|, relevant taken as a set).
- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests/unit -v && uv run pyright && uv run ruff check . && uv run ruff format --check .` → all PASS, 0 errors.
- [ ] **Step 5: Commit.** `git add backend/src/rag_eval/metrics.py backend/tests/unit/test_metrics.py && git commit -m "feat(metrics): hit, MRR, precision, recall, ceilings, percentile, tokens/s"`

---

### Task 2: Tables and `score_run`

**Files:**
- Modify: `backend/src/rag_eval/models.py` (add after `Job`)
- Create: `backend/migrations/versions/<rev>_scoring.py` (via `task db:revision MSG=scoring`)
- Create: `backend/src/rag_eval/scoring.py`
- Test: `backend/tests/integration/test_scoring.py`

**Interfaces:**
- Consumes: `metrics.retrieval_scores`; `jobs.to_retrieve(session, run) -> list[int]`, `jobs.to_generate(session, run) -> list[RunResult]`.
- Produces:
  - `models.ScoringPass`: `id: Mapped[int]` PK, `run_id: Mapped[int]` FK `runs.id`, `created_at` (`DateTime(timezone=True)`, `server_default=func.now()`).
  - `models.Score`: `scoring_pass_id` (FK `scoring_passes.id`, PK), `question_id` (`BigInteger`, FK `questions.id`, PK), `metric: Mapped[str]` (`Text`, PK), `value: Mapped[float | None]` (`Double`), `details: Mapped[dict[str, Any] | None]` (`JSONB(none_as_null=True)`). No relationships, no cascade, no extra index (§5.2).
  - `scoring.score_run(session: Session, run: Run) -> ScoringPass`
  - Test helper in `test_scoring.py`: `finished(session, **changes) -> Run` (below), reused by Tasks 3 and 4.

- [ ] **Step 1: Write the failing tests** in `test_scoring.py`. Helper, mirroring `test_jobs.start` (three lines repeated, not shared):

  ```python
  CONFIG = RunConfig("bge-m3", 3, "llama3.2", "v1", 4096)

  def finished(session, **changes) -> Run:
      fake = FakeOllama()
      embed_corpus(session, fake, "bge-m3")
      job = enqueue_run(session, fake, "fixture", replace(CONFIG, **changes))
      assert run_once(session, fake, Event()) is True and job.status == "done"
      return job.run
  ```
  Also a helper `rows(session, pass_id) -> list[Score]` and `passes(session) -> int` (count of `ScoringPass`).
  - `test_score_run_writes_pass`: `p = score_run(session, run)`; `p.run_id == run.id`; 80 rows; `{s.metric for s in rows} == {f"{m}@{c}" for m in ("hit", "mrr", "precision", "recall") for c in (1, 3)}`; all `details is None`; for each row, `s.value == getattr(metrics, name)(rr.passage_ids, q.relevant_passage_ids, c)` with `name, _, c = s.metric.partition("@")` and `rr`, `q` that question's `RunResult` and `Question`.
  - `test_score_run_changes_nothing_it_reads`: snapshot every column of the run's `RunResult` rows and of the `Run` row (tuples via `select(RunResult.__table__)` / `select(Run.__table__)`); `score_run`; `session.flush(); session.expire_all()`; snapshots equal.
  - `test_rescoring_adds_a_pass`: two `score_run` calls → two passes with different IDs, same `{(question_id, metric): value}` map.
  - `test_refuses_unanswered_run`: finished run, then on one `RunResult` set `answer = messages = gen_timings = None`, flush; `pytest.raises(ValueError, match="1 questions not answered")`; `passes(session)` unchanged.
  - `test_refuses_unretrieved_run`: `embed_corpus` + `enqueue_run` only (no `run_once`); `pytest.raises(ValueError, match="10 questions not retrieved")`; `passes(session)` unchanged.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_scoring.py -v` → FAIL (`ModuleNotFoundError: No module named 'rag_eval.scoring'`).
- [ ] **Step 3: Add the models, generate the migration.** `ScoringPass`, `Score` in `models.py` (docstring on `Score`: "quality metrics only; latency is read from `run_results`"). Then `task db:up && task db:revision MSG=scoring`; check the file: `down_revision = "22b4abceba37"`, creates `scoring_passes` then `scores`, downgrade drops `scores` then `scoring_passes`, nothing else. Rename the file to `<rev>_scoring.py` if Alembic named it otherwise.
- [ ] **Step 4: Implement `score_run`** in `scoring.py` (module docstring: "Scoring passes: write one from a stored run, summarize it, print it. Reads `runs`/`run_results`, never writes them."). Refuse first, retrieve before generate: `f"run {run.id} is not complete: {n} questions not retrieved"` / `"… not answered"`. Then add the pass, load `(question_id, passage_ids, relevant_passage_ids)` for the run in one join, `session.add_all` the `Score` rows, `flush`, return. No commit.
- [ ] **Step 5: Run to verify they pass.** `cd backend && uv run pytest tests/integration/test_scoring.py tests/integration/test_migrations.py -v && uv run pyright` → all PASS (`alembic check` confirms models match the migration).
- [ ] **Step 6: Commit.** `git add backend/src/rag_eval/models.py backend/migrations/versions/*_scoring.py backend/src/rag_eval/scoring.py backend/tests/integration/test_scoring.py && git commit -m "feat(scoring): scoring_passes and scores tables, score_run"`

---

### Task 3: `pass_summary` and `run_summary`

**Files:**
- Modify: `backend/src/rag_eval/scoring.py`
- Test: `backend/tests/integration/test_scoring.py`

**Interfaces:**
- Consumes: `metrics.precision_max`, `recall_max`, `percentile`, `tokens_per_s`; `pipeline.context_overflow(t, num_ctx) -> bool`; Task 2's `finished`, `score_run`.
- Produces (frozen dataclasses, exactly as §5.4):
  - `MetricSummary(metric: str, mean: float | None, scored: int, unscored: int, max: float | None)`
  - `Percentiles(p50: float | None, p95: float | None, n: int)`
  - `RunSummary(questions: int, answered: int, overflow: int, latency: dict[str, Percentiles], tokens_per_s: float | None)`; `latency` keys in order `embed, search, generate, prompt_eval, eval, total`
  - `pass_summary(session: Session, pass_id: int) -> list[MetricSummary]`
  - `run_summary(session: Session, run: Run) -> RunSummary`

- [ ] **Step 1: Write the failing tests** (append to `test_scoring.py`).
  - `test_pass_summary`: on a k = 3 pass: `[m.metric for m in s] == ["hit@1", "hit@3", "mrr@1", "mrr@3", "precision@1", "precision@3", "recall@1", "recall@3"]`; all `scored == 10`, `unscored == 0`; each `mean == approx(fmean(values of its rows))`; `max`: `precision@1 == 1.0`, `precision@3 == approx(0.63333333)`, `recall@1 == approx(0.65333333)`, `recall@3 == approx(0.91)`; hit and mrr `max is None`.
  - `test_pass_summary_reads_one_pass`: score the run twice; `pass_summary` of each pass has every `scored == 10`.
  - `test_pass_summary_k_outside_cutoffs`: `finished(session, k=2)`; names `…@1, …@2` in the same order; `precision@2.max == approx(0.75)`, `recall@2.max == approx(0.8066667)`.
  - `test_unscored_rows`: on a pass, add `Score(metric="x")` for all 10 questions, 9 with values and one `value=None`; set one `recall@3` row's value to `None`; flush. Then `x` is last, `scored == 9`, `unscored == 1`, `mean == fmean(the 9)`, `max is None`; `recall@3`: `scored == 9`, `unscored == 1`, `max == approx(mean of recall_max(len(relevant), 3) over the other 9 questions)`.
  - `test_run_summary`: finished k = 3 run: `questions == answered == 10`, `overflow == 0`; `list(latency) == ["embed", "search", "generate", "prompt_eval", "eval", "total"]`; every `n == 10` and `0 <= p50 <= p95`; `latency["eval"] == Percentiles(4.0, 4.0, 10)`; `latency["prompt_eval"].p50 == metrics.percentile([r.gen_timings.prompt_eval_ms for r in rows], 0.5)` (same for 0.95); `tokens_per_s == 500.0`.
  - `test_run_summary_overflow`: `finished(session, num_ctx=64)` → `overflow == 10`.
  - `test_run_summary_of_unstarted_run`: `embed_corpus` + `enqueue_run` only → `questions == 10`, `answered == 0`, `overflow == 0`, every component `== Percentiles(None, None, 0)`, `tokens_per_s is None`.
  - `test_run_summary_drops_missing_timings`: finished run; one row's `gen_timings = dataclasses.replace(t, eval_ms=None, prompt_eval_ms=None)`; flush → `latency["eval"].n == latency["prompt_eval"].n == 9`, `latency["generate"].n == latency["total"].n == 10`, `tokens_per_s == 500.0`.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_scoring.py -v` → new tests FAIL (`ImportError: cannot import name 'pass_summary'`).
- [ ] **Step 3: Implement both.** `pass_summary`: one query of `(metric, value, cardinality(relevant_passage_ids))` for the pass; group in Python; order by `(prefix index in ("hit", "mrr", "precision", "recall"), int(cutoff))` for those names, then everything else alphabetically; `mean` = `statistics.fmean` of non-null values or `None`; `max` only for `precision@c` / `recall@c`, averaged over rows with a value. `run_summary`: `questions` = count of `SubsetQuestion` for `run.subset_id`; per component the non-`None` values per row (`embed_timings.wall_ms`, `search_ms`, `gen_timings.wall_ms`, `.prompt_eval_ms`, `.eval_ms`, and `total` = embed + search + generate only for rows with `gen_timings`); `Percentiles(percentile(v, 0.5), percentile(v, 0.95), len(v))`; `overflow` = count of rows with `gen_timings` where `pipeline.context_overflow(gen_timings, run.num_ctx)`.
- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests/integration/test_scoring.py -v && uv run pyright` → all PASS.
- [ ] **Step 5: Commit.** `git commit -am "feat(scoring): pass_summary and run_summary"`

---

### Task 4: `report`, CLI, `task rescore`, docs

**Files:**
- Modify: `backend/src/rag_eval/scoring.py`, `Taskfile.yml` (after `jobs:retry`), `CLAUDE.md`, `docs/roadmap.md`
- Test: `backend/tests/integration/test_scoring.py`

**Interfaces:**
- Consumes: Task 3's summaries; `pipeline.positive`; `models.Subset` (subset name for the run line).
- Produces: `report(session: Session, scoring_pass: ScoringPass) -> str`, `main() -> None`, `task rescore RUN=…`.

- [ ] **Step 1: Write the failing tests.**
  - `test_report`: on a finished k = 3 run's pass, `text = report(session, p)`; asserts on lines split by whitespace (layout is the builder's): a line starting `run {run.id}` containing `fixture`, `bge-m3:latest`, `k=3`, `llama3.2`, `v1`, `4096`; a line with `pass {p.id}`, `scored 10/10`, `answered 10`, `overflow 0`; a header line whose tokens end `["@1", "@3"]`; lines starting `hit`, `mrr`, `precision`, `recall`; exactly two lines starting `max` (after `.strip()`), the precision one reading `1.00 0.63`, the recall one `0.65 0.91`; lines starting `embed`, `search`, `generate`, `prompt eval`, `eval`, `total`; a line starting `tokens/s` containing `500.0`.
  - `test_report_prints_metric_without_cutoff`: add `Score(metric="x", value=1.0)` for every question of the pass; `report` has a line whose tokens are `["x", "1.00"]` below the `recall` max line.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_scoring.py -v` → FAIL (`ImportError: cannot import name 'report'`).
- [ ] **Step 3: Implement `report` and `main`.** `report` follows §5.4's sample: run line, pass line ("scored X/Y" = questions with at least one valued row over `RunSummary.questions`), retrieval table (cutoffs as columns from the `@` names, 2 decimals, `  max` row under precision and recall), names without `@` one per line below, latency table (ms, 0 decimals, `-` for `None`, `prompt eval` and `eval` indented under `generate`), `tokens/s` with 1 decimal and `(Σ eval tokens / Σ eval time)`. `main`: argparse `prog="python -m rag_eval.scoring"`, positional `run` with `type=pipeline.positive`; then exactly §5.4's block — `with Session(engine) as session, session.begin():` get the run inside it (`sys.exit(f"run {n} not found")`), `score_run`, `print(report(...))`; `except ValueError as e: sys.exit(str(e))`. `if __name__ == "__main__": main()`.
- [ ] **Step 4: Add the task and docs.**
  - `Taskfile.yml`: `rescore` with `desc: Score a finished run and print its metrics (task rescore RUN=7)`, `dir: backend`, `requires: vars: [RUN]`, cmds `task: db:up`, `task: db:migrate`, `uv run python -m rag_eval.scoring {{.RUN}}`.
  - `CLAUDE.md` (§5.5): latency row → "from `run_results` timings: embed, search and generation wall ms, prompt-eval and eval ms, tokens/s (Σ eval tokens / Σ eval time). p50/p95 per run (linear interpolation)"; recall caveat → "up to 77 in the test split", plus precision capped by `|R| / k` when a question has fewer relevant passages than k, and `task rescore` prints both ceilings; the per-sample score table bullet → quality metrics in the score table (scoring pass × question × metric, cutoff in the name, e.g. `hit@5`), latency and the overflow count computed from `run_results` on read; command block → `task rescore RUN=7   # score a finished run, print metrics (B6 adds JUDGE=)`.
  - `docs/roadmap.md`: delete B5's "Score job kind for the worker; " (keep "`task rescore RUN=…` runs inline and prints the metric table."); add to B6: "- A score job kind: widen `jobs_kind`, add `scoring_pass_id`, dispatch on `kind` in `run_once`; a finished run auto-enqueues it." and drop the now-duplicate auto-enqueue clause from B6's existing bullet, keeping "`task rescore … JUDGE=… PROMPT=…`".
- [ ] **Step 5: Run everything.** `task check && task test` → green.
- [ ] **Step 6: Acceptance by hand on the dev DB (§7).** With `ollama` stopped (`systemctl stop ollama`):
  - `task rescore RUN=1` → `pass N  scored 20/20 questions  answered 20  overflow 0`, columns `@1 @3 @5`, precision max `1.00 0.85 0.75`, recall max `0.33 0.58 0.71`, latency and tokens/s.
  - Its `generate` p50/p95 match `task db:shell` → `SELECT percentile_cont(ARRAY[0.5, 0.95]) WITHIN GROUP (ORDER BY (gen_timings->>'wall_ms')::float) FROM run_results WHERE run_id = 1;`
  - A second `task rescore RUN=1` prints the same metrics under a new pass ID.
  - `task rescore RUN=999` exits non-zero with `run 999 not found`.
  - Restart Ollama, `task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1` with the worker running, `task rescore RUN=<new>` before it finishes → exits non-zero naming `not retrieved` or `not answered`.
- [ ] **Step 7: Commit.** `git add backend/src/rag_eval/scoring.py backend/tests/integration/test_scoring.py Taskfile.yml CLAUDE.md docs/roadmap.md && git commit -m "feat(scoring): task rescore prints retrieval metrics and latency"`
