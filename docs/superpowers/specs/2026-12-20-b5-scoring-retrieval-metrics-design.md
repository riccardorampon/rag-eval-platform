# B5 `scoring-retrieval-metrics` — Design

Date: 2026-12-20. Status: draft for approval.
Parent: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md` (v1 design, §5.3 scoring pass, §5.5 metrics,
§5.6 run detail and compare, §6 unscored judge scores), `docs/roadmap.md` (B5 entry; B6, B8, B9 read what B5 stores),
`docs/superpowers/specs/2026-12-19-b3-rag-pipeline-design.md` (`run_results`, `Timings`, `context_overflow`),
`docs/superpowers/specs/2026-12-20-b4-worker-jobs-design.md` (jobs, resume queries, B5's forward path).
Branch: `features/scoring-retrieval-metrics`, from `develop` at `f90cd63` (B4 merged), merged into `develop`.

## 1. Intent

B5 turns a finished run into numbers. After B5:
- `task rescore RUN=…` reads a complete run, writes one scoring pass with per-question retrieval scores (hit, MRR,
  precision, recall at a few cutoffs), and prints the metric table plus latency p50/p95, tokens/s and the
  context-overflow count, in the terminal, in milliseconds, with Ollama down;
- the tables B6 fills with judge verdicts exist, and take a `null` score or a judge's reasoning without a redesign;
- one module of pure functions holds every metric definition, pinned by hand-computed unit tests;
- one module of read functions builds the summaries that `task rescore` prints now and B8/B9's routes serve later.

This reaches **M1, the headless lab**: run a config on a subset with `task run`, read its retrieval quality and
latency with `task rescore`.

## 2. Goals, non-goals, anti-goals

**Goals**
- `scoring_passes` and `scores` tables and their models, in one new Alembic revision after `22b4abceba37`.
- `rag_eval/metrics.py`: pure metric functions (hit, MRR, precision, recall, their ceilings, cutoffs, percentile,
  tokens/s).
- `rag_eval/scoring.py`: `score_run`, `pass_summary`, `run_summary`, `report`, and the `rescore` CLI.
- `task rescore RUN=…`. CLAUDE.md and roadmap brought in line with the decisions below.

**Non-goals (later branches)**
- B6: the `score` job kind (widening `jobs_kind`, `scoring_pass_id` on `jobs`, `run_once` dispatching on `kind`), judge
  columns on `scoring_passes`, judge prompts and calls, answer correctness, faithfulness, failure categories, `null`
  scores from parse failures, auto-enqueuing a score job when a run finishes, `JUDGE=` / `PROMPT=` on `task rescore`,
  re-printing an old pass and listing a run's passes.
- B7+: API routes and UI. B5's summary functions are written to be called by them; B5 adds no route.
- B9: the "shared questions only" restriction (an optional `question_ids` argument on both summary functions).
- Metrics after v1: context precision and recall, answer relevancy.

**Anti-goals**
- Scoring that writes to `runs` or `run_results`, or calls a model. B5's scoring only reads them.
- A pass left half-written: a pass row exists only with all its score rows.
- Recall or precision read without their cap: every printed recall and precision has its "max" beside it.
- Two definitions of one number: the overflow threshold stays in `pipeline.context_overflow`, the percentile and the
  metrics live once in `metrics.py`, and B8/B9 call `scoring.py`'s summaries instead of re-deriving them.
- Latency copied into each pass: it's a property of the run, read from `run_results`.
- numpy, scipy, Ragas, DeepEval or any metric library. Plain Python and `statistics`.
- A test that calls the real Ollama, or a unit test that needs the DB.

## 3. Constraints (checked on 2026-12-20 on `develop` at `f90cd63` and in the dev DB, not from memory)

- **Data, test split (707 questions)**: no question repeats a relevant ID, none has an empty list, every relevant ID is
  in the corpus. More than 1 relevant: 553; more than 3: 447; more than 5: 355; more than 10: 208; more than 20: 72;
  more than 157: **0**. Max **77**, median 6. CLAUDE.md's "up to 157 in BioASQ" doesn't hold for the test split
  (probably the train split; not checked). `dev-20`: 9 questions with > 5 relevant, 8 with > 10.
- **Ceilings on `dev-20`** (mean over its 20 questions): recall max 0.334 / 0.576 / 0.709 at @1 / @3 / @5; precision
  max 1.00 / 0.85 / 0.75. A run can't do better than these.
- **Fixture**: 10 questions with relevant counts `[1, 1, 1, 1, 1, 2, 3, 4, 4, 5]` (`data.make_fixture` samples
  questions with ≤ 5 relevant), 223 passages, subset `fixture` in ID order. At k = 3, three questions have more relevant
  passages than k. Ceilings at k = 3: recall max **0.65333…** (@1) and **0.91** (@3); precision max **1.0** (@1) and
  **0.63333…** (@3).
- **`llm.Timings`** (frozen): `wall_ms` (`perf_counter` around the call), `total_ms`, `load_ms`, `prompt_eval_ms`,
  `prompt_eval_count`, `eval_ms`, `eval_count`, all `float | None` / `int | None` except `wall_ms`. **Embed**: Ollama
  sets `total_ms`, `load_ms`, `prompt_eval_count`; `prompt_eval_ms`, `eval_ms`, `eval_count` are `None` (seen in run 1
  and in `FakeOllama.embed`). **Chat**: every field set.
- **`run_results`**: PK `(run_id, question_id)`; `passage_ids bigint[]` and `scores float8[]` (index = rank − 1, same
  length by check constraint); `embed_timings` (`TimingsJSON`, not null), `search_ms` (not null), and `messages`,
  `answer`, `gen_timings` all null or all set. `pipeline.retrieve` raises `ValueError` on fewer than `k` hits, so a
  stored row has exactly `k` passage IDs, distinct (exact search over `embeddings` keyed by passage).
- **`pipeline.context_overflow(t, num_ctx)`**: `(prompt_eval_count or 0) + (eval_count or 0) >= num_ctx - 1`. B3 left
  "an overflow count per run" to B5 and asked that nobody copy the threshold.
- **Completeness, derived from data (B4)**: `jobs.to_retrieve(session, run)` (subset questions with no row) and
  `jobs.to_generate(session, run)` (rows with `answer IS NULL`). Both empty = the run is complete.
- **Real run on the dev DB**: run 1, `dev-20`, `bge-m3:latest`, k = 5, `qwen3.5:4b`, prompt `v1`, `num_ctx` 4096, job
  `done`, 20 answered rows, 0 overflows. `bge-m3:latest` fully embedded (40,181). `load_ms` is 100–175 ms on warm
  calls in that run: not a cold-start signal.
- **`statistics.quantiles(..., method="inclusive")` raises `StatisticsError` on one value** on Python 3.12.12 (checked);
  it handles one value only from 3.13.
- **`FakeOllama.chat`**: `prompt_eval_count` = words of the messages, `prompt_eval_duration` = 1 ms per prompt word,
  `eval_count` = words of the reply (default `"fake answer"` → 2), `eval_duration` = 2 ms per output word. So every
  fake answer has `eval_ms = 4.0` and tokens/s = **500.0**. `wall_ms` and `search_ms` are real clock readings: not
  deterministic.
- **Integration harness**: `rag_eval_test`, fixture loaded once per session, each test in a savepoint session (code
  under test may commit). `test_jobs.py` already gets a finished run: `start(session, fake)` (embeds the corpus,
  `enqueue_run` with `RunConfig("bge-m3", 3, "llama3.2", "v1", 4096)`) then `run_once(session, fake, Event())`.
- **Migration head**: `22b4abceba37` (jobs). `test_migrations.py`: `upgrade head`, `alembic check` (models match),
  `downgrade base` (only `alembic_version` left), `upgrade head`.
- **Conventions in place**: the caller owns the transaction (`data.py`, `jobs.enqueue_run`); CLIs are
  `python -m rag_eval.<module>` wrapped by a `task` that runs `db:up` (and `db:migrate` when it writes); check
  constraints and JSONB columns declared in the model and the migration; no test tier has `__init__.py`, so test
  basenames differ across tiers.
- **GPU work outside the worker lock** (B4 §8): B5's `task rescore` makes no model call, so it can't skew a timed stage.
  B6's judge will.

## 4. Approaches (decided in conversation)

1. **What a scoring pass is before B6.**
   - **Chosen: `scoring_passes(id, run_id, created_at)`, nothing else.** B6 adds its judge columns (nullable, so B5's
     passes read as "no judge") in its own migration, in whatever shape its exploration settles on (one prompt version
     or one per judged metric). Which metrics a pass ran is visible from its score rows. No metrics version: the
     deterministic inputs never change, so scores change only when the metric code does; after a fix, re-score and read
     the newest pass, and `created_at` places a pass against `git log`.
   - Rejected: nullable judge columns now (guessing B6's shape). A list of computed metrics (duplicates the rows). A
     metrics version string or git SHA (a SHA is wrong with an uncommitted working tree, the normal dev state; a
     hand-bumped version is forgotten).
2. **Scores table.**
   - **Chosen: `scores(scoring_pass_id, question_id, metric)` PK, `value double NULL`, `details jsonb NULL`. Metric
     names are free text; the cutoff is in the name (`hit@5`). One pass is written in one transaction.** A row
     describes itself without joining `runs`, and the same name means the same metric across runs with different k
     (B9). One transaction means a pass exists only complete: no status column. Per-question commits are B6's call for
     the slow judge.
   - Rejected: a CHECK on metric names (a migration for every new metric). A separate `cutoff` column or k read from
     the run (more columns or joins for the same information). Committing per question in B5 (a pass takes
     milliseconds; a partial pass would need a marker).
3. **Cutoffs.**
   - **Chosen: every metric at each of 1, 3, 5, 10 that is ≤ k, plus k.** `hit@1` and `precision@1` show rank quality;
     runs with different k compare at a shared cutoff (B9). `mrr@1` equals `hit@1` and `precision@1`: kept for
     uniformity. Cost: 240 rows per pass for `dev-20` at k = 5, about 14k for `test-all` at k = 20.
   - Rejected: only at k (runs with different k can't be lined up). Every cutoff 1..k (rows nobody reads).
4. **Definitions.**
   - **Chosen: precision divides by c; MRR is 0 when nothing relevant is in the top c; recall divides by the full
     relevant count; relevant IDs are taken as a set.** Both caps shown as a "max": recall's `min(c, |R|) / |R|` and
     precision's mirror `min(c, |R|) / c`, as the mean over the scored questions, computed on read from
     `questions.relevant_passage_ids`.
   - Rejected: a normalized recall (`/ min(c, |R|)`): not the metric the design names. Showing only the recall cap
     (on `dev-20` precision@5 can't pass 0.75 either). Storing the ceiling (derivable from immutable data).
5. **Latency.**
   - **Chosen: computed on read from `run_results`; score rows are for quality metrics only.** Latency belongs to the
     run, was measured once, and doesn't depend on a pass. B9 compares runs, not passes. A latency bug fixed in code
     fixes every past run's numbers.
   - Per question: embed (`embed_timings.wall_ms`), search (`search_ms`), generate (`gen_timings.wall_ms`), prompt eval
     (`gen_timings.prompt_eval_ms`), eval (`gen_timings.eval_ms`), total (embed + search + generate). Wall clock for
     embed and generate (what you wait for). Total is a sum: the stages run apart. `load_ms` left out (noise when warm).
   - Tokens/s per run: Σ `eval_count` ÷ Σ `eval_ms` × 1000 (throughput, weighted by tokens). The per-question rate
     (same function on one row) is for B8's drill-down.
   - Rejected: per-question latency as score rows (copied into every pass; B9 would pick an arbitrary pass). Median of
     per-question rates (short answers are dominated by fixed overhead). Ollama's `total_ms` as the headline (leaves
     out the HTTP round trip).
6. **Percentiles.**
   - **Chosen: linear interpolation, by hand**: sort, `h = (n − 1) · p`, interpolate between `floor(h)` and
     `ceil(h)`. Same definition as Postgres `percentile_cont`, numpy's default and `quantiles(method="inclusive")`. Its
     p50 is the median; n = 1 needs no special case; empty input returns `None`. `None` values are dropped by the
     caller.
   - Rejected: nearest-rank (p50 is the lower middle value at even n; p95 jumps between samples at n = 20).
     `statistics.quantiles` (fails at n = 1 on 3.12; computes 99 cut points for two).
7. **Where aggregates live.**
   - **Chosen: `metrics.py` (pure math) and `scoring.py` (DB: write a pass, load rows, build summaries).**
     `pass_summary` is per pass (quality), `run_summary` per run (latency, overflow). Math in Python over loaded rows,
     not SQL: one definition, and a pass is at most ~14k rows. Results are frozen dataclasses.
   - Rejected: one combined summary (latency would need a pass). SQL aggregates (a second definition of the
     percentile and the ceilings). Summaries inside `jobs.py` (no job involved).
8. **Score job and scorability.**
   - **Chosen: no score job in B5; B4's forward path moves to B6 unchanged.** Nothing in B5 would enqueue one, and
     every real question a score job raises (per-question commits, resume, progress, stop, GPU under the worker lock)
     comes from the judge. B5's migration leaves `jobs` alone. The roadmap is updated.
   - **Chosen: a run is scorable when it's complete**, from the data: `to_retrieve` and `to_generate` both empty. Same
     rule B6's judge needs (it needs answers); `run_summary` never describes a half-generated run as if whole.
   - **Chosen: `task rescore` inline, a new pass every call, no Ollama.**
   - Rejected: building and testing the job path now (no caller; B6 reshapes it). Scorable after retrieval only (the
     rule would tighten in B6; partial latency). The job's `done` status as the rule (the data already says it, and
     works for requeued jobs).
9. **What `task rescore` prints.**
   - **Chosen: run config, pass ID, scored / answered / overflow counts, the retrieval table with cutoffs as columns and
     a "max" row under precision and recall, latency p50/p95 per component, tokens/s.** Re-printing an old pass is
     deferred to B6: in B5 re-scoring is milliseconds and gives the same numbers unless the metric code changed.
   - Rejected: `--pass ID` and a pass listing now (they earn their place when a pass costs minutes of judge calls).

## 5. Decided design

### 5.1 Layout (new/changed)

```
backend/
  migrations/versions/<rev>_scoring.py    # scoring_passes + scores, down_revision = "22b4abceba37"
  src/rag_eval/
    models.py                             # + ScoringPass, Score
    metrics.py                            # new: pure metric functions
    scoring.py                            # new: score_run, pass_summary, run_summary, report, CLI
  tests/
    unit/test_metrics.py                  # new
    integration/test_scoring.py           # new
Taskfile.yml                              # + rescore
CLAUDE.md                                 # metrics section, rescore command
docs/roadmap.md                           # score job kind moves from B5 to B6
```

### 5.2 Tables and migration

`scoring_passes`

| Column | Type | Notes |
|---|---|---|
| `id` | `serial PK` | |
| `run_id` | `int not null FK → runs` | |
| `created_at` | `timestamptz not null default now()` | |

`scores`

| Column | Type | Notes |
|---|---|---|
| `scoring_pass_id` | `int not null FK → scoring_passes` | PK part 1 |
| `question_id` | `bigint not null FK → questions` | PK part 2 |
| `metric` | `text not null` | PK part 3. `hit@5`, `mrr@5`, `precision@5`, `recall@5`, …; free text, no check |
| `value` | `double precision` | nullable: B6 stores `null` for an unscored judge reply. B5 always sets it |
| `details` | `jsonb` | nullable, `JSONB(none_as_null=True)` (Python `None` is SQL NULL). B6: verdict, reasoning, raw output. B5: always null |

- Models `ScoringPass` and `Score` in `models.py`. No `relationship()` needed by B5 (the builder may add
  `ScoringPass.run` if it reads better).
- **No index** beyond the PKs: every read is by `scoring_pass_id`, the PK's first column.
- **No `ON DELETE CASCADE`**: nothing deletes runs or passes yet.
- **`question_id` references `questions`**, not `run_results`: a composite FK would need `run_id` copied into every
  score row.
- **Rollback**: downgrade drops `scores`, then `scoring_passes`. The migration only adds tables: no existing row is
  touched, and B4 code runs unchanged on either side of it. `test_migrations.py` passes unchanged.

### 5.3 `rag_eval/metrics.py`

No DB, no Ollama. Imports only the stdlib and `rag_eval.llm.Timings`.

```python
CUTOFFS = (1, 3, 5, 10)

def cutoffs(k: int) -> list[int]                        # sorted({c for c in CUTOFFS if c <= k} | {k})
def hit(ranked: Sequence[int], relevant: Collection[int], c: int) -> float
def mrr(ranked, relevant, c) -> float                   # reciprocal rank; its mean over questions is the MRR
def precision(ranked, relevant, c) -> float
def recall(ranked, relevant, c) -> float
def precision_max(n_relevant: int, c: int) -> float     # min(c, n) / c
def recall_max(n_relevant: int, c: int) -> float        # min(c, n) / n
RETRIEVAL = {"hit": hit, "mrr": mrr, "precision": precision, "recall": recall}  # keys are stored names
CEILINGS = {"precision": precision_max, "recall": recall_max}
def retrieval_names(k) -> dict[str, tuple[str, int]]           # {"hit@1": ("hit", 1), …} for every cutoff
def retrieval_scores(ranked, relevant, k) -> dict[str, float]   # {"hit@1": …, "mrr@1": …, …} for every cutoff
def percentile(values: Sequence[float], p: float) -> float | None
def tokens_per_s(timings: Iterable[Timings]) -> float | None
```

With `top = ranked[:c]` and `R = set(relevant)`:

| function | value |
|---|---|
| `hit` | `1.0` if any of `top` is in `R`, else `0.0` |
| `mrr` | `1 / rank` of the first of `top` in `R` (rank counted from 1), else `0.0` |
| `precision` | `len(set(top) & R) / c` |
| `recall` | `len(set(top) & R) / len(R)` |

- **Guards**: the four metrics raise `ValueError` when `c < 1`, `len(ranked) < c`, or `R` is empty; the two ceilings
  when `c < 1` or `n_relevant < 1`. None of these occurs in today's data; the error names the broken input.
- **`cutoffs`**: k = 1 → `[1]`; 2 → `[1, 2]`; 3 → `[1, 3]`; 5 → `[1, 3, 5]`; 7 → `[1, 3, 5, 7]`; 10 →
  `[1, 3, 5, 10]`; 20 → `[1, 3, 5, 10, 20]`. Raises `ValueError` for k < 1.
- **`retrieval_names`**: names `f"{metric}@{c}"` for every `RETRIEVAL` key and every cutoff of k, ordered hit, mrr,
  precision, recall, each by cutoff, mapped to `(metric, c)`. This is the one place the names are made: readers
  generate the expected names from `run.k` and look them up, never parse stored strings. Stored names are the
  `RETRIEVAL` keys, not function names: renaming a function changes nothing in the database.
- **`retrieval_scores`**: `RETRIEVAL[metric](ranked, relevant, c)` for every entry of `retrieval_names(k)`.
- **`percentile`**: `p` in [0, 1] (else `ValueError`); empty → `None`; sorts a copy; `h = (len − 1) · p`,
  `lo = floor(h)`, result `v[lo] + (h − lo) · (v[lo + 1] − v[lo])` (no `lo + 1` read when `h` is whole).
- **`tokens_per_s`**: over the timings whose `eval_ms` is set and > 0 and `eval_count` is set:
  `1000 · Σ eval_count / Σ eval_ms`; `None` when none qualify. One row in → that question's rate.

### 5.4 `rag_eval/scoring.py`

```python
class IncompleteRun(Exception): ...   # score_run refuses a run with questions left to retrieve or answer

@dataclass(frozen=True)
class MetricSummary:
    metric: str             # "recall@5"
    mean: float | None      # statistics.fmean over non-null values; None if none
    scored: int             # rows with a value
    unscored: int           # rows with value NULL (B6)
    ceiling: float | None   # precision@c / recall@c: mean ceiling over the scored questions; else None

@dataclass(frozen=True)
class PassSummary:
    scored: int                    # questions with at least one valued row
    metrics: list[MetricSummary]   # retrieval names in `retrieval_names` order, then others alphabetically

@dataclass(frozen=True)
class Percentiles:
    p50: float | None
    p95: float | None
    n: int                  # questions that had this timing

@dataclass(frozen=True)
class RunSummary:
    questions: int          # subset size
    answered: int           # rows with an answer
    overflow: int           # rows where pipeline.context_overflow(gen_timings, run.num_ctx)
    latency: dict[str, Percentiles]   # keys in order: embed, search, generate, prompt_eval, eval, total (ms)
    tokens_per_s: float | None

def score_run(session, run: Run) -> ScoringPass
def pass_summary(session, pass_id: int) -> PassSummary
def run_summary(session, run: Run) -> RunSummary
def report(session, scoring_pass: ScoringPass) -> str
def main() -> None
```

- **`score_run`**: raises `IncompleteRun` when `jobs.to_retrieve(session, run)` is non-empty ("run N is not complete:
  M questions not retrieved") or `jobs.to_generate(session, run)` is non-empty ("… M questions not answered"),
  writing nothing. Otherwise adds a `ScoringPass(run_id=run.id)`, loads the run's `run_results` joined to
  `questions.relevant_passage_ids`, and adds one `Score` per (question, name) from
  `metrics.retrieval_scores(row.passage_ids, relevant, run.k)`, `details=None`; flushes and returns the pass. A metric
  guard's `ValueError` (broken stored data) propagates with a note naming the run and question. **The
  caller owns the transaction** (as `enqueue_run`): the CLI wraps it in `session.begin()`, so a pass is written whole
  or not at all. It reads `runs`, `run_results`, `questions` and never modifies them.
- **`pass_summary`**: reads the run's `k`, then loads the pass's rows with each question's relevant count in one query,
  groups by metric and counts the questions with at least one valued row (`PassSummary.scored`). Order: the names of
  `metrics.retrieval_names(k)` in its order; any other name (B6) after them, alphabetically. `ceiling` uses
  `metrics.CEILINGS` with the `(metric, c)` that `retrieval_names` maps the name to, averaged over the questions whose
  value is non-null; `None` for names outside it.
- **`run_summary`**: loads only the timing columns of the run's `run_results` (`messages` holds every full prompt;
  works on an incomplete run too: `answered` says how far it got;
  only scoring requires completeness). Per component, the per-question values with `None` dropped, then
  `metrics.percentile(values, 0.5)` and `(values, 0.95)`; `total` only for rows with `gen_timings`. `tokens_per_s` =
  `metrics.tokens_per_s` over the rows' `gen_timings`. `overflow` uses `pipeline.context_overflow` (never a copy of
  the threshold).
- **`report`**: the text `task rescore` prints, built from `pass_summary` and `run_summary` (shape below; the numbers
  are invented). Retrieval metrics are a table with one column per cutoff of `run.k`, each cell looked up by name; a
  "max" row (the `ceiling` field) under precision and recall. Metrics outside `retrieval_names(run.k)` (none in B5)
  print one per line below it.

  ```
  run 1  dev-20  bge-m3:latest  k=5  qwen3.5:4b  prompt v1  ctx 4096  temp 0
  pass 3  scored 20/20 questions  answered 20  overflow 0

  retrieval        @1     @3     @5
  hit            0.55   0.80   0.85
  mrr            0.55   0.66   0.67
  precision      0.55   0.42   0.36
    max          1.00   0.85   0.75
  recall         0.06   0.13   0.19
    max          0.33   0.58   0.71

  latency ms       p50     p95
  embed             41      58
  search           152     171
  generate        1580    2410
    prompt eval    370     520
    eval           940    1610
  total           1770    2630
  tokens/s        98.2   (Σ eval tokens / Σ eval time)
  ```
  "scored X/Y" is `PassSummary.scored` over `RunSummary.questions`.
- **CLI** `python -m rag_eval.scoring RUN` (argparse, `RUN` a positive int via `pipeline.positive`):
  `with Session(engine) as session, session.begin():` `run = session.get(Run, RUN)`, `None` → exit non-zero
  "run N not found"; `scoring_pass = score_run(session, run)`; print `report(session, scoring_pass)` (still inside the
  block: the pass commits when it closes). The `get` goes inside `begin()`: in SQLAlchemy 2 a `get` first starts a
  transaction, and a later `session.begin()` raises `InvalidRequestError`. `IncompleteRun` → `sys.exit(message)` (the
  block rolls back, nothing is written). Any other error, a metric guard's included, keeps its traceback. No `llm.connect()`: Ollama may be down.

### 5.5 Taskfile, CLAUDE.md, roadmap

| Task | Does |
|---|---|
| `rescore RUN=…` | `requires: vars: [RUN]`, `dir: backend`, `db:up`, `db:migrate`, then `uv run python -m rag_eval.scoring {{.RUN}}` |

- No new dependencies, no new `.env` keys, no Compose change.
- **CLAUDE.md**:
  - Metrics table, latency row: "from `run_results` timings: embed, search and generation wall ms, prompt-eval and eval
    ms, tokens/s (Σ eval tokens / Σ eval time). p50/p95 per run (linear interpolation)".
  - The recall caveat: "up to 77 in the test split", and precision is capped by `|R| / k` when a question has fewer
    relevant passages than k; `task rescore` prints both ceilings.
  - "All metric results go in one per-sample score table" becomes: quality metrics go in the score table (scoring
    pass × question × metric, cutoff in the name, e.g. `hit@5`); latency and the overflow count are computed from
    `run_results` on read.
  - Command block: `task rescore RUN=7` (B6 adds `JUDGE=`).
- **Roadmap**: B5's "Score job kind for the worker" moves to B6's bullets ("a score job kind: widen `jobs_kind`, add
  `scoring_pass_id`, dispatch on `kind` in `run_once`; a finished run auto-enqueues it"). B5's "done when" unchanged.

## 6. Test plan

**Unit** (`tests/unit/test_metrics.py`, no DB, no Ollama):
- **Basic case**: `ranked = [10, 20, 30, 40, 50]`, `relevant = [30, 99]`: hit@1 = 0, hit@3 = 1; mrr@1 = 0,
  mrr@3 = mrr@5 = 1/3; precision@3 = 1/3, precision@5 = 1/5; recall@1 = 0, recall@3 = recall@5 = 1/2.
- **First passage relevant**: `relevant = [10]`: hit@1 = mrr@1 = precision@1 = recall@1 = 1; precision@5 = 0.2.
- **Nothing relevant retrieved**: `relevant = [98, 99]`: every metric 0 at every cutoff.
- **More relevant than k**: 8 relevant, 3 of them at ranks 2, 4, 5 of `ranked`: recall@5 = 3/8, precision@5 = 3/5,
  mrr@5 = 1/2, hit@1 = 0; `recall_max(8, 5) = 5/8`, `precision_max(8, 5) = 1`.
- **Fewer relevant than c**: `precision_max(1, 5) = 0.2`, `recall_max(1, 5) = 1`, `recall_max(1, 1) = 1`.
- **Duplicate relevant IDs**: `[30, 30]` gives the same values as `[30]`.
- **Guards**: `c = 0`, `c > len(ranked)`, empty `relevant`, `n_relevant = 0` → `ValueError`.
- **`cutoffs`**: the k → list table in §5.3, and `ValueError` for 0.
- **`retrieval_scores`**: exact key list for k = 5 (`hit@1, hit@3, hit@5, mrr@1, …, recall@5`) and values equal to the
  single functions.
- **`percentile`**: `[7]` → 7 at p = 0.5 and 0.95; `[10, 20]` → 15 and 19.5; `1..20` → 10.5 and 19.05; unsorted input
  gives the same result as sorted; p = 0 → min, p = 1 → max; `[]` → `None`; p outside [0, 1] → `ValueError`.
- **`tokens_per_s`**: two timings (eval 10 tokens / 100 ms, 30 / 200 ms) → 1000 · 40 / 300 = 133.33… (not the mean of
  the rates, 125); a timing with `eval_ms = None` or `0` is skipped; only skipped → `None`; one timing → its rate.

**Integration** (`tests/integration/test_scoring.py`, `rag_eval_test` + fixture, savepoint session, `FakeOllama`; a
finished run via B4's path: embed the corpus, `enqueue_run` with k = 3, `run_once` to `done`):
- **score_run**: one pass for the run; 80 score rows (10 questions × 4 metrics × cutoffs `[1, 3]`), names exactly
  `{hit,mrr,precision,recall}@{1,3}`, `details` null. Each row's value equals the `metrics` function applied to that
  question's stored `passage_ids` and `relevant_passage_ids` (checks the wiring; the math is the unit tier's).
- **scoring changes nothing it reads**: the run's `run_results` rows (all columns) and the `runs` row are equal before
  and after `score_run`.
- **re-scoring** the same run adds a second pass with the same 80 values.
- **incomplete runs are refused, writing nothing**: a run whose job was stopped mid-generate (B4's stop pattern) →
  `IncompleteRun` mentioning "not answered"; a freshly enqueued run → "not retrieved"; `scoring_passes` count
  unchanged.
- **broken stored data**: a question with an empty `relevant_passage_ids` → `score_run` raises `ValueError` with the
  note "run N, question Q".
- **pass_summary**: `PassSummary.scored = 10`; 8 summaries in order `hit@1, hit@3, mrr@1, mrr@3, precision@1,
  precision@3, recall@1, recall@3`; `scored = 10`, `unscored = 0`; each `mean` equals `fmean` of its rows; `ceiling`:
  precision@1 = 1.0, precision@3 = 0.6333…, recall@1 = 0.6533…, recall@3 = 0.91 (hand-computed in §3); hit and mrr
  `ceiling = None`.
- **unscored rows (B6's case)**: add to a pass one extra metric `x` with 9 valued rows and 1 `null` row → `scored = 9`,
  `unscored = 1`, mean over the 9; set one `recall@3` row's value to null → its `ceiling` averages the other 9
  questions' ceilings; `PassSummary.scored` stays 10. Nulling every row of one question → `PassSummary.scored = 9`.
- **run_summary**: `questions = answered = 10`, `overflow = 0`; `latency["eval"]` p50 = p95 = 4.0, n = 10;
  `latency["prompt_eval"]` p50 / p95 equal `metrics.percentile` of the rows' `prompt_eval_ms`; `tokens_per_s = 500.0`;
  every component has n = 10 and non-negative values (wall-clock values aren't pinned).
- **overflow**: a finished run with `num_ctx = 64` (every fixture prompt is longer) → `overflow = 10`.
- **report**: on the finished run's pass, the text contains the run line (with `temp 0`), `pass N`, `scored 10/10`, the header
  `@1 @3`, the rows `hit`, `mrr`, `precision`, `recall` and two `max` rows, and the latency rows and `tokens/s`
  with `500.0`.
- `test_migrations.py`: unchanged; passes with the new revision.

**Not automated**: the CLI's argument handling and exit codes (thin over `score_run` and `report`; checked by hand in
§7).

## 7. Acceptance

- `task check` and `task test` green. No test reaches the real Ollama.
- The roadmap's "done when": `test_metrics.py` pins each metric on hand-computed cases, including "nothing relevant
  retrieved" and "more relevant than k".
- `task db:migrate` applies the new revision on the dev DB; `test_migrations.py` passes unchanged.
- By hand on the dev DB:
  - `task rescore RUN=1` prints the run line, `pass N  scored 20/20 questions  answered 20  overflow 0`, the retrieval
    table at `@1 @3 @5` with "max" rows equal to §3's `dev-20` ceilings (0.33 / 0.58 / 0.71 and 1.00 / 0.85 / 0.75),
    latency p50/p95 and tokens/s. It works with Ollama stopped.
  - The generate p50/p95 match Postgres:
    `SELECT percentile_cont(ARRAY[0.5, 0.95]) WITHIN GROUP (ORDER BY (gen_timings->>'wall_ms')::float) FROM run_results WHERE run_id = 1;`
  - Running it twice prints the same metrics under two pass IDs.
  - `task rescore RUN=999` exits non-zero with "run 999 not found"; on an incomplete run (queue one with `task run`
    and rescore it before it finishes) it exits non-zero naming the unfinished stage. → **M1 reached.**

## 8. Calls made (correct if wrong)

- **`score_run` takes a `Run` and leaves the transaction to the caller**, like `enqueue_run`; the CLI owns
  `session.begin()` and does its run lookup inside it (builder check: a `get` before `begin()` raises).
- **`run_summary` works on incomplete runs**; only `score_run` requires completeness. B7's runs list may want latency
  for a run in progress.
- **The ceiling is averaged over the questions scored for that metric**, so a B6 null doesn't count against the max.
- **Unknown metric names sort after B5's, alphabetically**, in `pass_summary`.
- **Metric functions raise `ValueError` on impossible inputs** instead of returning 0: a short `passage_ids` or an
  empty relevant list means a bug upstream. The CLI exits cleanly only on `IncompleteRun` (a user error); a metric
  guard keeps its traceback, with the question named.
- **Metric names are generated from `run.k`, never parsed back** from stored strings (`metrics.retrieval_names`).
- **"scored X/Y" in the report** counts questions with at least one valued row; per-metric unscored counts get a column
  when B6 can produce them.
- **No `relationship()` on the new models, no cascade, no extra index.**
- **CLAUDE.md's "157" is corrected to 77 for the test split** without checking the train split.

## 9. Left to the builder

- Migration revision ID and file name.
- Exact print layout, number formatting (decimals per row) and error wording, within §5.4's shape.
- How `score_run` and the summaries load their rows (one join or two queries), and how `pass_summary` gets each
  question's relevant count (`cardinality()` in SQL or `len()` in Python).
- Where the integration tests' "finished run" helper lives: move `start` (and the `run_once` call) from `test_jobs.py`
  into `conftest.py` as a fixture or a shared helper, or repeat the three lines.
- Test function names; parametrization of the unit cases.
