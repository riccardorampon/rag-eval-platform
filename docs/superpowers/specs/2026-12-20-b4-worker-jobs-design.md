# B4 `worker-jobs` — Design

Date: 2026-12-20. Status: draft for approval.
Parent: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md` (v1 design, §5.3 Job, §5.4 run execution, §6),
`docs/roadmap.md` (B4 entry), `docs/superpowers/specs/2026-12-19-b3-rag-pipeline-design.md` (stages, `run_results`),
`docs/superpowers/specs/2026-12-13-b2-ollama-client-design.md` §5.4 (`embed_corpus`).
Branch: `features/worker-jobs`, from `develop` at `acc8cc1` (B3 merged), merged into `develop`.

## 1. Intent

B4 makes a run something you start and walk away from. After B4:
- `task run SUBSET=… EMBED=… K=… GEN=… PROMPT=…` checks the config, inserts a `runs` row and a `jobs` row, and prints
  the run ID;
- one worker process, in `task dev` and in Compose, claims the job and runs it stage by stage over the subset:
  ensure embeddings → warm up → retrieve all → warm up → generate all;
- every question's output is committed as soon as it exists, so a stopped, killed or failed job resumes where it
  left off and never regenerates or overwrites a stored result;
- the job row shows status, stage, progress and the error, for `task jobs` now and B7's runs list later.

In dev the worker runs under `watchfiles`, which restarts it on every code save: a restart in the middle of a job is
the normal case, not an edge case.

## 2. Goals, non-goals, anti-goals

**Goals**
- A `jobs` table and `Job` model, in one new Alembic revision.
- `rag_eval/jobs.py`: `enqueue_run`, `claim`, `run_once`, `run_job`, `requeue`, the two resume queries, and a CLI
  (`run`, `list`, `retry`).
- `rag_eval/worker.py`: the process (signals, advisory lock, poll loop).
- `embeddings.embed_corpus` gains a per-batch callback (the change B2 deferred to B4).
- `llm.capabilities(client, model)` over Ollama's `show`, so enqueuing catches a model that isn't pulled or is in the
  wrong role.
- `task run`, `task jobs`, `task jobs:retry`. `restart: unless-stopped` on the Compose worker.

**Non-goals (later branches)**
- B5: the `score` job kind, scoring tables, metrics, `task rescore`. B4's table takes the `score` kind without a
  redesign (§5.2).
- B6: a finished run job auto-enqueuing a score job.
- B7+: API routes (create run, list runs, progress) and UI. `enqueue_run` is written so B7's route can call it; B4 adds
  no route.
- Cancelling or deleting runs or jobs, priorities, parallel workers.

**Anti-goals**
- A stored `run_results` row overwritten, or an answer generated twice for the same (run, question).
- Two jobs running at once on the GPU (it distorts latency), including when `task dev` and `task up` both start a
  worker on the shared `db` volume.
- A timed stage that starts cold: a stage resumed after a restart is warmed up again, at the run's `num_ctx`.
- A job lost or stuck after the worker dies: no heartbeat to tune, no manual unlock.
- A failed job silently retried in a loop.
- A test that calls the real Ollama, or a unit test that needs the DB.

## 3. Constraints (checked on 2026-12-20 on `develop` at `acc8cc1`, not from memory)

- **`embeddings.embed_corpus(session, client, model) -> int`**: canonicalizes the model; counts `missing_count` at the
  start; loops over batches of 64 missing passages in ID order; inserts with `ON CONFLICT DO NOTHING`;
  **`session.commit()` after each batch**; logs `done/total` with an ETA; returns how many this call embedded. No hook
  for the caller. A finished model costs one count query.
- **`pipeline.retrieve` and `pipeline.generate` never commit and never warm up.** Ollama and DB errors propagate; no
  retries. `retrieve` raises `ValueError` on fewer than `k` hits. `generate` logs the context-overflow warning and
  returns normally. `pipeline.warm_up(client, config)` warms the embedding model, then the generator at
  `config.num_ctx`. `pipeline.passage_texts(session, ids)` returns texts in the order given.
- **`RunConfig`** is frozen; `__post_init__` canonicalizes both model names. Its field names and order match the `runs`
  columns (`embedding_model`, `k`, `generator`, `prompt_version`, `num_ctx`, `temperature`). `runs` has no status
  column by design: status belongs to the job row.
- **`run_results`**: PK `(run_id, question_id)`; retrieval done = row exists; generation done = `answer IS NOT NULL`
  (a check constraint keeps `messages`, `answer`, `gen_timings` all set or all null). The two resume queries are
  drafted in `tests/integration/test_pipeline.py::test_resume_queries`, with the comment "When B4 lands, test its
  functions instead".
- **`llm.connect()`**: `ollama.Client(host=os.environ["OLLAMA_URL"], timeout=300)`. A hung call fails after 300 s.
  `llm.list_models(client)` returns the names as Ollama lists them (canonical form). `llm.Client` (the protocol) has
  `embed`, `chat`, `list`; no `show`.
- **Ollama `show`, measured on the host**: `client.show("bge-m3:latest").capabilities == ["embedding"]`;
  `qwen3.5:4b` reports `["completion", "vision", "tools", "thinking"]`; a model that isn't pulled raises
  `ollama.ResponseError` with `status_code == 404`. Ollama's `/api/embed` also accepts many chat models, so a model in
  the wrong role isn't caught by the embed stage: it would embed the corpus with it.
- **`data.create_subset`** refuses to change an existing subset; subsets are looked up by `Subset.name` (unique).
- **`worker.py` today**: `basicConfig(level=INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")`, a
  `threading.Event` set by SIGTERM and SIGINT handlers, `while not stop.wait(2)`, logs `worker started, idle` and
  `worker stopped`. `tests/unit/test_worker.py` starts it as a subprocess (no DB), waits for the first line, sends
  SIGTERM or SIGINT, expects exit 0.
- **`watchfiles` 1.3.0** (`task dev:worker`: `uv run watchfiles "python -m rag_eval.worker" src`): on a change it
  sends **SIGINT, waits 5 s, then SIGKILL**, and starts the new process after the old one is gone. It restarts on file
  changes only, not when the process exits by itself.
- **Compose `worker`**: same image as the API, `command: python -m rag_eval.worker`, `init: true` (tini forwards
  signals), no `restart:`, no `stop_grace_period` (Docker's default: SIGTERM, 10 s, SIGKILL). Host dev and Compose
  share the `db` service and volume, so `task dev` and `task up` each start a worker on the same database.
- **One model call can outlast the grace period**: a CPU embed batch of 64 passages takes ~17 s (full corpus ~3 h,
  B2 §3); a `qwen3.5:9b` answer can take several seconds. A kill in the middle of a call is routine.
- **Integration harness**: `rag_eval_test`, fixture committed once per session (10 questions in ID order as subset
  `fixture`, 223 passages); each test runs in a savepoint session (`join_transaction_mode="create_savepoint"`), so
  `session.commit()` and `session.rollback()` inside code under test stay inside the outer transaction, which is rolled
  back after the test. `embed_corpus` already commits inside it (B2's resume test).
- **Postgres locking in that harness**: a row your own transaction locked isn't locked to you, and other connections
  can't see the test's uncommitted rows. `FOR UPDATE SKIP LOCKED` between two workers can't be exercised inside the
  savepoint session. Session-level advisory locks don't depend on rows, so two plain connections can test them.
- **`FakeOllama`**: records every call in `fake.calls` as `(name, kwargs)`; `chat(messages=[])` is the warm-up (returns
  `done_reason="load"`); `embed(input=[])` is the embedding warm-up. Default `models`: `bge-m3:latest`,
  `nomic-embed-text:latest`, `llama3.2:latest`. B2's resume test wraps `fake.embed` to raise on the Nth call
  (`monkeypatch.setattr`).
- **Migration head**: `bbb4beb2d177` (runs). `test_migrations.py` runs `upgrade head`, `alembic check`,
  `downgrade base` (only `alembic_version` left), `upgrade head`. If B5 is developed in parallel and also chains after
  `bbb4beb2d177`, Alembic gets two heads: merge with `uv run alembic merge heads -m "merge"` (roadmap).
- **Unit tests** run with an unroutable `DATABASE_URL`. No test tier has `__init__.py`: basenames must differ across
  tiers.

## 4. Approaches (decided in conversation)

1. **Job target.**
   - **Chosen: `run_id int NOT NULL FK runs`.** Every job is about a run: a run job fills it, and B5's score job scores
     one of its scoring passes. B5 adds a nullable `scoring_pass_id` FK with a check. B7 joins `jobs` to `runs`
     directly.
   - Rejected: a generic `target_id` without FK (no integrity, B7 joins differ per kind).
2. **`kind` and `status` types.**
   - **Chosen: `text` with a CHECK constraint.** B5 widens the `kind` check in its own migration.
   - Rejected: Postgres enums (a value can't be dropped on downgrade, and Alembic autogenerate misses value changes).
3. **Progress.**
   - **Chosen: stored for display, derived for control.** The job row carries `stage`, `done`, `total`, written in the
     same commit as each question's result (and after each embed batch). `run_job` never reads them to decide what to
     do: it derives the remaining work from the data (`missing_count`, the two resume queries).
   - Rejected: deriving progress on read (B7 would GROUP BY `run_results` per run, count 40k passages for embedding
     jobs, and need another rule for score jobs). A percentage (can't show "embedding 1,280 / 40,181").
4. **Claiming and crashes.**
   - **Chosen: a worker-level advisory lock.** At startup the worker takes `pg_try_advisory_lock(WORKER_LOCK)` on a
     dedicated connection held for its whole life, and waits while another worker holds it. Holding it, it's the only
     worker, so any `running` job is an orphan: the claim takes `running` jobs first, then `queued`, with
     `FOR UPDATE SKIP LOCKED`. A killed worker's connection drops, Postgres releases the lock, and the next worker
     resumes the job.
   - Rejected: resetting `running` to `queued` at startup (with `task dev` and `task up` both up, the second worker
     resets the first one's job, both run it, one crashes on the `run_results` PK). Holding the job's row lock for the
     whole job (two workers would run two different jobs on one GPU; an idle-in-transaction connection for hours).
     A heartbeat column (a timeout to tune, for a problem the lock solves).
5. **Graceful stop.**
   - **Chosen: check the stop event after each committed question and each committed embed batch; on stop, set the
     job back to `queued` and exit 0.** The in-flight call is never interrupted. If it outlasts the grace period the
     process is killed, the job stays `running`, and approach 4 resumes it: stopped and killed end in the same state
     except for what B7 shows meanwhile.
   - Rejected: leaving the job `running` on a clean stop (B7 shows "running" with no worker). An `interrupted` status
     (behaves exactly like `queued`). Longer grace periods (losing one call is fine).
6. **Where the code lives.**
   - **Chosen: `jobs.py` for everything about jobs** (enqueue, claim, stages, resume queries, requeue, CLI) **and
     `worker.py` for the process only** (signals, lock, loop, `llm.connect()`). Tests call `run_once` / `run_job`
     directly with a savepoint session, `FakeOllama` and a `threading.Event`.
   - Rejected: all of it in `worker.py` (the `task run` CLI would live in the worker module). A `runs.py` plus a
     `jobs.py` (B5 adds a score stage next to the run stage; one module dispatching on `kind` is enough).
7. **Embedding stage.**
   - **Chosen: `embed_corpus` with the job's own session and a new `on_batch` callback, called after each commit.**
     The callback writes progress, commits and checks stop; raising there never loses the committed batch.
   - Rejected: a separate session for embedding (it couldn't see the test's uncommitted job and run rows in the
     savepoint harness). Calling the callback before the commit (progress in the same commit, but a stop would throw
     the batch away).
8. **Failures.**
   - **Chosen: any exception fails the job, no per-question retry; continue by requeuing the same row**
     (`task jobs:retry JOB=…`). Local Ollama failures are systemic (server down, model missing, out of memory, the
     300 s timeout): a retry a moment later fails the same way, and resume is free.
   - Rejected: a new job row per attempt (B7 would have to pick "the latest job per run" everywhere). An automatic
     requeue or a retry with backoff (a systemic failure would loop).
9. **Enqueue checks.**
   - **Chosen: `enqueue_run` checks everything, including that each model is pulled and fits its role, with one
     `show` call per model (Ollama must be up to enqueue).** It's the trust boundary for both the CLI and B7's route.
     A misspelled generator otherwise fails only after the embed and retrieve stages, possibly hours later; swapped
     models (`EMBED=qwen3.5:4b GEN=bge-m3`) would embed the whole corpus with a chat model first.
   - Rejected: CLI-only checks (B7 would repeat them). No model check (late failure). A `list_models` check (catches
     typos, not swapped roles; `show` does both in one call).
10. **Seeing progress before the UI.**
    - **Chosen: worker logs plus `task jobs`**, a 20-line listing that is also where `jobs:retry` gets its job ID.
    - Rejected: a separate `task runs` (runs and jobs are one-to-one in B4). A `--watch` mode (`watch task jobs`).

## 5. Decided design

### 5.1 Layout (new/changed)

```
backend/
  migrations/versions/<rev>_jobs.py       # jobs table, down_revision = "bbb4beb2d177"
  src/rag_eval/
    models.py                             # + Job
    jobs.py                               # new: enqueue, claim, run_once, run_job, requeue, resume queries, CLI
    worker.py                             # process: signals, advisory lock, poll loop
    embeddings.py                         # embed_corpus(..., on_batch=None)
    llm.py                                # + show in Client, + capabilities()
  tests/
    fake_ollama.py                        # + show
    unit/test_llm.py                      # + capabilities tests
    unit/test_worker.py                   # deleted (moves to integration)
    integration/test_jobs.py              # new
    integration/test_worker.py            # new: the process test, now with Postgres
    integration/test_pipeline.py          # test_resume_queries calls jobs.to_retrieve / jobs.to_generate
    integration/test_embeddings.py        # + on_batch test
Taskfile.yml                              # + run, jobs, jobs:retry
docker-compose.yml                        # worker: restart: unless-stopped
CLAUDE.md                                 # one architecture line, task commands
```

### 5.2 Table and migration

| Column | Type | Notes |
|---|---|---|
| `id` | `serial PK` | |
| `kind` | `text not null` | CHECK `kind IN ('run')` (`jobs_kind`); B5 widens it to `('run', 'score')` |
| `run_id` | `int not null FK → runs` | |
| `status` | `text not null default 'queued'` | CHECK `status IN ('queued', 'running', 'done', 'failed')` (`jobs_status`) |
| `stage` | `text` | null until the first stage starts; `embed`, `retrieve`, `generate` (B5: `score`). No check: display only |
| `done` | `int not null default 0` | items finished in the current stage, earlier attempts included |
| `total` | `int not null default 0` | items in the current stage |
| `error` | `text` | full traceback of the failure; cleared on requeue |
| `created_at` | `timestamptz not null default now()` | |
| `started_at` | `timestamptz` | set by the first claim, kept on later claims |
| `finished_at` | `timestamptz` | set on `done` and on `failed`; cleared on requeue |

- Model `Job` in `models.py`, checks declared in `__table_args__` and in the migration (as B3 did for `run_results`).
- **No index** beyond the PK: the claim scans a table of a few hundred rows at most.
- **No unique constraint on `run_id`**: only `enqueue_run` creates run jobs, one per new run, and requeue reuses the
  row.
- **No `ON DELETE CASCADE`**: nothing deletes runs or jobs yet.
- **B5's forward path** (not built here): widen `jobs_kind`, add `scoring_pass_id int FK → scoring_passes` (nullable)
  and CHECK `(kind = 'score') = (scoring_pass_id IS NOT NULL)`. `run_id` stays required: a score job's run.
- **Compatibility**: `test_migrations.py` passes unchanged. Downgrade drops `jobs`.

### 5.3 `rag_eval/embeddings.py`

`embed_corpus(session, client, model, on_batch: Callable[[int], None] | None = None) -> int`: after each batch's
`session.commit()` and log line, calls `on_batch(done)` where `done` is the number embedded so far by this call.
Nothing else changes; `task data:embed` passes no callback.

### 5.3a `rag_eval/llm.py` and `tests/fake_ollama.py`

- `Client` gains `def show(self, model: str) -> ollama.ShowResponse: ...` (the real client's signature).
- `def capabilities(client: Client, model: str) -> list[str] | None`: `client.show(model).capabilities or []`; returns
  `None` when Ollama answers `ResponseError` with `status_code == 404` (not pulled). Other errors propagate.
- `FakeOllama.show(model)`: records `("show", {"model": model})`; raises `ResponseError("model … not found",
  status_code=404)` for a model not in `self.models`; otherwise returns a `ShowResponse` whose `capabilities` are
  `["embedding"]` for the default embedding models (`bge-m3:latest`, `nomic-embed-text:latest`) and `["completion"]`
  for any other listed model. How the fake decides (a name → capabilities dict beside `models`, or a rule) is the
  builder's call, as long as a test can list a model with either role.

### 5.4 `rag_eval/jobs.py`

```python
class Stopped(Exception): ...          # raised by run_job when the stop event is set

def config_of(run: Run) -> RunConfig   # RunConfig(**{f.name: getattr(run, f.name) for f in fields(RunConfig)})
def to_retrieve(session, run: Run) -> list[int]          # question IDs, subset position order
def to_generate(session, run: Run) -> list[RunResult]    # rows with answer IS NULL, subset position order
def enqueue_run(session, client, subset: str, config: RunConfig) -> Job
def claim(session) -> Job | None
def run_job(session, client, job: Job, stop: threading.Event) -> None
def run_once(session, client, stop: threading.Event) -> bool
def requeue(session, job_id: int) -> Job
def main() -> None
```

- **`to_retrieve` / `to_generate`**: B3's drafted queries from `test_resume_queries`, unchanged in meaning: subset
  questions of the run's subset with no `run_results` row for the run; the run's rows with `answer IS NULL`, joined to
  `subset_questions` for the order.
- **`enqueue_run`**: all checks before any insert, each raising `ValueError` with a message naming the bad value:
  1. subset exists by name;
  2. `config.prompt_version in pipeline.prompt_versions()`;
  3. `config.k >= 1` and `config.num_ctx >= 1`;
  4. `llm.capabilities(client, m)` for each model (both already canonical): `None` → `"{m} is not pulled; run ollama
     pull {m}"`; `"embedding"` missing for `config.embedding_model` → `"{m} is not an embedding model"`;
     `"completion"` missing for `config.generator` → `"{m} is not a generator (chat) model"`.

  Then adds `Run(subset_id=…, **asdict(config))` and `Job(kind="run", run=…)`, flushes, returns the job. **The caller
  owns the transaction** (the `data.py` convention): the CLI wraps the call in `session.begin()`, so both rows are
  written or neither. A duplicate config on the same subset is allowed, silently.
- **`claim`**:
  ```sql
  SELECT * FROM jobs WHERE status IN ('running', 'queued')
  ORDER BY (status = 'running') DESC, id LIMIT 1 FOR UPDATE SKIP LOCKED
  ```
  If a row comes back: `status = 'running'`, `started_at = coalesce(started_at, now())`, commit, return it; else
  `None`. Orphaned `running` jobs (only possible after a kill, approach 4) resume before new work starts.
- **`run_job`** (dispatch: `kind == "run"` is the only kind in B4). With `run = job.run`, `config = config_of(run)`,
  `n = ` subset size, and `step(stage, done, total)` meaning "set the three progress fields and commit":
  1. **embed**: `total = ` passage count; `already = total - embeddings.missing_count(session, config.embedding_model)`;
     `step("embed", already, total)`; `embed_corpus(session, client, config.embedding_model, on_batch=cb)` where `cb(d)`
     does `step("embed", already + d, total)` then `check_stop()`.
  2. **retrieve**: `ids = to_retrieve(session, run)`; `step("retrieve", n - len(ids), n)`; if `ids`:
     `pipeline.warm_up(client, config)`, then per ID in order: load the question text, `r = pipeline.retrieve(...)`,
     add `RunResult(run_id, question_id, passage_ids=[h.passage_id …], scores=[h.score …],
     embed_timings=r.embed_timings, search_ms=r.search_ms)`, `job.done += 1`, commit, `check_stop()`.
  3. **generate**: `rows = to_generate(session, run)`; `step("generate", n - len(rows), n)`; if `rows`:
     `pipeline.warm_up(client, config)`, then per row: `g = pipeline.generate(client, config, question_text,
     pipeline.passage_texts(session, row.passage_ids))`, set `row.messages`, `row.answer`, `row.gen_timings` together,
     `job.done += 1`, commit, `check_stop()`.
  4. **finish**: `status = 'done'`, `finished_at = now()`, commit.

  `check_stop()` raises `Stopped` when `stop.is_set()`. A stage with nothing left does no warm-up and no model call.
  Stored rows are never rewritten: retrieve only inserts rows `to_retrieve` returned, generate only updates rows
  `to_generate` returned; the PK turns a bug here into an error, not an overwrite.
- **`run_once`**: `job = claim(session)`; `None` → return `False`. Log the claim (job, run, kind, and "resuming" when
  `started_at` was already set). Then `run_job(...)`:
  - **`Stopped`**: `session.rollback()`, `status = 'queued'` (stage, progress, `started_at` kept), commit, log, return
    `True`.
  - **`Exception`**: `session.rollback()`, `status = 'failed'`, `error = traceback.format_exc()`,
    `finished_at = now()`, commit, `log.exception(...)`, return `True`. If that commit itself fails (DB gone), the
    exception propagates: the worker exits, the job stays `running`, and the next worker resumes it.
  - `KeyboardInterrupt` and `SystemExit` are not caught: same state as a kill.
  - Success: log it, return `True`.
- **`requeue`**: the job must be `failed`, else `ValueError`; sets `status = 'queued'`, `error = None`,
  `finished_at = None`, commits.
- **CLI** `python -m rag_eval.jobs {run,list,retry}`, `logging.basicConfig(level=INFO)`:
  - `run --subset S --embed M --k N --gen M --prompt V [--num-ctx 4096]`: argparse checks as `task ask` (`choices`
    from `prompt_versions()`, positive ints via the same helper as `pipeline._positive`, made shared); builds
    `RunConfig`; `client = llm.connect()`; `enqueue_run` in `session.begin()`; prints `run 7 queued (job 7)`.
    `ValueError` → exit non-zero with the message.
  - `list`: the last 20 jobs, newest first, one line each: job ID, run ID, status, stage, `done/total`, subset name,
    config (`embedding_model k generator prompt_version num_ctx`), and the last line of `error` when failed.
  - `retry JOB`: `requeue`, prints `job N queued`.
- **Logging** (logger `rag_eval.jobs`): claim / resume / finish / stop / failure lines with job, run and stage; one line
  at each stage start with the items left; a progress line at a regular interval during retrieve and generate.
  `embed_corpus` keeps its per-batch ETA line; `generate` keeps its overflow warning.

### 5.5 `rag_eval/worker.py`

```python
POLL_SECONDS = 2
WORKER_LOCK = <a fixed bigint>   # the pg_try_advisory_lock key; any constant not used elsewhere

def try_worker_lock(conn) -> bool    # SELECT pg_try_advisory_lock(WORKER_LOCK)
def main() -> None
```

- `main`:
  1. logging as today; stop event and SIGTERM/SIGINT handlers as today;
  2. `client = llm.connect()` once;
  3. `with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as lock_conn:` log `worker started`; until `try_worker_lock(lock_conn)`: log
     `waiting for the worker lock` once, `if stop.wait(POLL_SECONDS): return`;
  4. loop until stop: `lock_conn.execute(select(1))` (if Postgres restarted, the lock is gone: this raises and the
     worker exits non-zero); `with Session(engine) as session: claimed = jobs.run_once(session, client, stop)`; if not
     claimed, `stop.wait(POLL_SECONDS)`;
  5. log `worker stopped`, exit 0.
- The lock connection is in `AUTOCOMMIT`, so neither the lock nor the per-loop ping leaves it idle in a transaction
  for the length of a job. A session-level advisory lock is released only when the Postgres connection really closes
  (or by `pg_advisory_unlock`), not when SQLAlchemy returns a connection to its pool (that only rolls back): the
  worker releases it by exiting.
- `FOR UPDATE SKIP LOCKED` in `claim` stays as the claim idiom, but the advisory lock is what guarantees one worker.

### 5.6 Taskfile, Compose, CLAUDE.md

| Task | Does |
|---|---|
| `run SUBSET=… EMBED=… K=… GEN=… PROMPT=… [NUM_CTX=…]` | `requires: vars: [SUBSET, EMBED, K, GEN, PROMPT]`, `db:up`, `db:migrate`, then in `backend`: `uv run python -m rag_eval.jobs run --subset … --embed … --k … --gen … --prompt …`, adding `--num-ctx` only when set |
| `jobs` | `db:up`, then `uv run python -m rag_eval.jobs list` |
| `jobs:retry JOB=…` | `requires: vars: [JOB]`, `db:up`, then `uv run python -m rag_eval.jobs retry {{.JOB}}` |

- `dev:worker` unchanged (`watchfiles` with its default 5 s SIGINT timeout).
- `docker-compose.yml`: `restart: unless-stopped` on `worker`. No `stop_grace_period`.
- No new dependencies, no new `.env` keys.
- **CLAUDE.md**:
  - Architecture: after "One job at a time", add that one worker holds a Postgres advisory lock, so a second worker
    (e.g. `task dev` and `task up` on the shared DB) waits; and "don't run `task up`'s worker while developing worker
    code: during a `watchfiles` restart it can take the job over with the image's older code".
  - Developer experience command block: add `task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1`,
    `task jobs`, `task jobs:retry JOB=…`.

## 6. Test plan

**Unit** (`tests/unit`): `test_worker.py` is deleted from this tier. `test_llm.py` gains: `llm.capabilities` with
`FakeOllama` returns `["embedding"]` for `bge-m3:latest`, `["completion"]` for `llama3.2:latest`, `None` for a model
not in `fake.models`; a `ResponseError` with another status (a fake wrapper) propagates. Everything else in B4 touches
the DB.

**Integration** (`tests/integration`, `rag_eval_test` + fixture, savepoint session, `FakeOllama`):
- `test_jobs.py`:
  - **enqueue**: `enqueue_run(session, fake, "fixture", RunConfig("bge-m3", 3, "llama3.2", "v1", 4096))` creates one
    `Run` with canonical names and the config columns, and one `queued` `run` job with `done = total = 0`.
  - **enqueue rejects**, writing nothing (`runs` and `jobs` counts unchanged): unknown subset, unknown prompt version,
    `k = 0`, `num_ctx = 0`, an embedding model and a generator not in `fake.models`, swapped roles
    (`embedding_model="llama3.2"`, and separately `generator="bge-m3"`).
  - **claim**: with jobs in every status, it returns the oldest `running` before any `queued`, ignores `done` and
    `failed`, sets `running` and `started_at`; claiming a job that already had `started_at` keeps it; returns `None`
    when nothing is claimable.
  - **full run**: `run_once` on a fresh run job of the `fixture` subset returns `True`; the job is `done` with
    `finished_at`, `stage = 'generate'`, `done = total = 10`; 223 embeddings exist for the model; 10 `run_results`
    rows, all with answers. Call order on `fake.calls`: embed batches; embed warm-up (`input=[]`); chat warm-up
    (`messages=[]`) with the run's `num_ctx`; 10 query embeds; the two warm-ups again; 10 timed chats with the same
    `num_ctx`. A second `run_once` returns `False`.
  - **resume after a failure mid-generate**: wrap `fake.chat` to raise `RuntimeError` on the 4th call with non-empty
    `messages`. `run_once` → job `failed`, `error` contains `RuntimeError`, `finished_at` set, 3 answers stored,
    retrieval complete. Snapshot those 3 rows. `requeue`, `run_once` → `done`; the 3 rows are unchanged
    (`answer`, `messages`, `gen_timings` equal the snapshot); exactly 7 timed chats in the second attempt, preceded by
    a warm-up.
  - **resume after a kill mid-retrieve**: wrap `fake.embed` to raise `KeyboardInterrupt` on the 4th query embed
    (non-empty `input`, after the corpus is embedded). It propagates out of `run_once`; the job stays `running` with
    3 rows. `run_once` again claims it (running first), warms up, retrieves only the 7 missing questions, generates
    all 10, ends `done`.
  - **stop mid-generate**: a wrapper sets the stop event during the 2nd timed chat. `run_once` → job `queued`,
    `stage = 'generate'`, `done = 2`, 2 answers stored; clear the event, `run_once` → `done`.
  - **stop mid-embed**: the stop event set during the first embed batch. `run_once` → job `queued`, `stage = 'embed'`,
    `done = 64`, 64 embeddings stored (the batch was kept); resume completes.
  - **requeue** refuses a `queued`, `running` and `done` job.
  - **advisory lock**: two connections from a test-local engine with `poolclass=NullPool` on `db_engine.url`
    (pooled connections from `db_engine` would keep the lock after `close()`, leaking it into later tests):
    `try_worker_lock` is true on the first, false on the second; after the first closes, true on the second. Dispose
    the engine at the end.
- `test_pipeline.py`: `test_resume_queries` calls `jobs.to_retrieve(session, run)` and `jobs.to_generate(session, run)`
  instead of its inline copies; same assertions (`to_generate` returns rows: compare their `question_id`s).
- `test_embeddings.py`: `embed_corpus(..., on_batch=calls.append)` on the fixture records `[64, 128, 192, 223]`, and at
  each call the embeddings are already committed (count from inside the callback equals the argument).
- `test_worker.py` (moved from unit; the subprocess inherits the test `DATABASE_URL` set by the integration conftest,
  and `OLLAMA_URL` from `.env`; `llm.connect()` doesn't contact Ollama):
  - parametrized on SIGTERM and SIGINT: the worker logs `worker started`, exits 0 after the signal;
  - with the test holding `WORKER_LOCK` on its own `NullPool` connection (as above): the worker logs
    `worker started`, then `waiting for the worker lock`; SIGTERM → exit 0.
  - The tests take the `db_engine` fixture, so `rag_eval_test` exists and is migrated before the subprocess starts.
  - The worker claims nothing here: no job is committed in `rag_eval_test`.
- `test_migrations.py`: unchanged; passes with the new revision.
- Not tested automatically: `FOR UPDATE SKIP LOCKED` between two live workers (can't be seen from the savepoint
  session; the advisory lock is the guarantee and is tested).

**Manual** (real Ollama, by hand): §7.

## 7. Acceptance

- `task check` and `task test` green. No test reaches the real Ollama.
- The roadmap's "done when": `test_jobs.py`'s full-run and resume tests pass (fixture, `FakeOllama`, interruption
  mid-stage, resumed to completion with stored rows untouched).
- `task db:migrate` applies the new revision on the dev DB; `test_migrations.py` passes unchanged.
- By hand, with `bge-m3` fully embedded in the dev DB (otherwise the job embeds it first, ~3 h on the CPU):
  - `task dev`, then `task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1` prints a run ID; `task jobs`
    shows it moving through `retrieve` and `generate`;
  - saving a file under `backend/src` mid-generate restarts the worker; the log shows the stop (or the kill) and the
    resume; the job ends `done` with 20 answered rows;
  - with `task dev` running, `task up` starts a Compose worker that logs `waiting for the worker lock`;
  - `task run` with a model that isn't pulled, and with `EMBED=qwen3.5:4b GEN=bge-m3`, exits non-zero with the
    message, and `task jobs` shows no new job.

## 8. Calls made (correct if wrong)

- **`stage` has no CHECK constraint** (display only, and B5 adds `score`); `kind` and `status` do, because code
  branches on them.
- **`done` and `total` are `NOT NULL DEFAULT 0`**, not nullable until the first stage.
- **`finished_at` is set on `failed` too**, so B7 can show when a job failed; requeue clears it.
- **`error` holds the full traceback**; `task jobs` shows its last line.
- **`requeue` only accepts `failed` jobs.** Re-running a `done` run would be a new run.
- **Accepted limits (decided after the builder check):**
  - **The dev worker stays down after a DB outage.** `task db:reset`, or `task down` after `task up`, stops the shared
    `db`; the worker exits non-zero (traceback in the `task dev` output) and `watchfiles` doesn't restart it until the
    next file save. No reconnect loop. Compose's `restart: unless-stopped` covers the Compose worker.
  - **Both workers up (`task dev` + `task up`)**: during a dev restart the Compose worker can take the lock and resume
    the job with the image's code. Still one job at a time; documented in CLAUDE.md instead of prevented.
  - **GPU work outside the lock**: `task ask`, `task data:embed` and B5's inline `task rescore` don't take the worker
    lock. Running one during a timed stage skews that run's latency; you start them yourself, so it isn't prevented.
- **`run_once` is the testable unit** that includes claim and failure handling; `run_job` holds the stages. The worker
  loop around them has no logic beyond the lock and the poll.
- **The worker pings the lock connection once per loop iteration**, not during a job: a Postgres restart mid-job fails
  the job's own session anyway.
- **`pipeline._positive` becomes shared** (made public in `pipeline.py` and imported by `jobs.py`), not copied.
- **The progress log interval during retrieve and generate** is the builder's; a fixed count (every 10 or 25
  questions) is enough.
- **No `task runs`, no `--watch`, no per-question detail in `task jobs`.**
- **`task run` also runs `db:migrate`** (it writes rows), like `data:import` and `data:embed`; `task jobs` only
  `db:up`.

## 9. Left to the builder

- Migration revision ID and file name; the `WORKER_LOCK` constant's value.
- Exact log, print and error message wording, and the `task jobs` column layout, within §5.4.
- Whether `step` and `check_stop` are local closures or small private functions.
- Test function names and how the fake wrappers count calls (counting only calls with non-empty `messages` / `input`
  keeps warm-ups out of the count).
- How the question texts are loaded for retrieve and generate (per question or one query per stage).
