# B4 `worker-jobs` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A run is something you start and walk away from: `task run` checks the config and queues a `runs` row plus a `jobs` row; one worker process claims the job and runs embed → retrieve → generate, committing each item, so a stopped, killed or failed job resumes without regenerating or overwriting anything.

**Architecture:** `rag_eval/jobs.py` owns everything about jobs (enqueue with model checks, claim, the stage loop, resume queries, requeue, CLI). `rag_eval/worker.py` is only the process: signals, a session-level Postgres advisory lock on a dedicated AUTOCOMMIT connection (one worker at a time; any `running` job it sees is an orphan), and the poll loop around `jobs.run_once`. Progress columns on the job row are for display; what to do next is always derived from the data (`missing_count`, `to_retrieve`, `to_generate`).

**Tech Stack:** Python 3.12, SQLAlchemy 2.1, Alembic, Postgres (`FOR UPDATE SKIP LOCKED`, `pg_try_advisory_lock`), official `ollama` client (`show`), pytest, pyright, go-task, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-20-b4-worker-jobs-design.md` (read it with this plan; § numbers refer to it).

## Global Constraints

- Branch `features/worker-jobs` (checked out), merged into `develop`.
- No new dependencies, no new `.env` keys, no model names in code or the Taskfile.
- No test calls the real Ollama (`FakeOllama` everywhere). Unit tests need no DB (unroutable `DATABASE_URL`).
- `jobs.py` and `worker.py` import `rag_eval.db` only inside `main()`.
- Migration `down_revision = "bbb4beb2d177"`. `tests/integration/test_migrations.py` passes unchanged. If B5 also chained after `bbb4beb2d177`: `uv run alembic merge heads -m "merge"`.
- Job statuses exactly `queued`, `running`, `done`, `failed`; kinds exactly `run`; stages `embed`, `retrieve`, `generate`.
- Stored `run_results` rows are never rewritten: retrieve only inserts rows `to_retrieve` returned; generate only updates rows `to_generate` returned.
- A stage with nothing left does no warm-up and no model call. A stage with work warms up first (`pipeline.warm_up(client, config)`), every attempt.
- Any exception fails the job (no retries); `KeyboardInterrupt`/`SystemExit` are not caught.
- Test basenames unique across tiers (no `__init__.py`).
- Run single tests as B3 did: `cd backend && uv run pytest <path> -v` (integration needs `task db:up` once).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **`task jobs:retry JOB=<an ID that doesn't exist>`.** Expected: `ValueError("job N not found")`, exit non-zero with that message, not an `AttributeError` traceback. Pinned in Task 3 (`test_requeue_refuses`).
2. **`K` larger than the corpus** (e.g. `K=500` on 223 passages). Expected: the job ends `failed` at stage `retrieve` with `pipeline.retrieve`'s "hits for k=" message in `error`, no `run_results` rows, not stuck `running`. Pinned in Task 4 (`test_k_larger_than_corpus_fails_job`).
3. **Ollama dies in the middle of embedding the corpus** (hours of work). Expected: committed batches kept, job `failed` with `stage = 'embed'`, `done = 64`; after requeue embedding continues from 64, not 0, and the run completes. Pinned in Task 4 (`test_failure_mid_embed_keeps_batches`).
4. **A requeued job whose data is already complete** (e.g. it failed on the final `done` commit). Expected: the next attempt makes no model call at all and ends `done`. Pinned in Task 4 (`test_complete_run_requeued_makes_no_calls`).
5. **`task run` while Ollama is down.** Expected: `enqueue_run` raises before inserting anything (the `show` call fails); the CLI exits non-zero with the message, no traceback. Pinned in Task 3 (`test_enqueue_with_ollama_down_writes_nothing`); the CLI catch is in Task 5.

---

### Task 1: `llm.capabilities` and `FakeOllama.show`

**Files:**
- Modify: `backend/src/rag_eval/llm.py`, `backend/tests/fake_ollama.py`
- Test: `backend/tests/unit/test_llm.py`

**Interfaces:**
- Produces:
  - `llm.Client.show(self, model: str) -> ollama.ShowResponse` (protocol method)
  - `llm.capabilities(client: Client, model: str) -> list[str] | None` — `None` when not pulled (404).
  - `FakeOllama.show(model: str) -> ShowResponse`; records `("show", {"model": model})`. Capabilities: `["embedding"]` for `bge-m3:latest` and `nomic-embed-text:latest`, `["completion"]` for any other name in `self.models`; `ResponseError(f"model '{model}' not found", status_code=404)` otherwise. Put `show` above `list` (the class comment explains why `list` is last).

- [ ] **Step 1: Write the failing tests** in `test_llm.py`:
  - `test_capabilities_by_role`: `fake = FakeOllama()`; `capabilities(fake, "bge-m3:latest") == ["embedding"]`; `capabilities(fake, "llama3.2:latest") == ["completion"]`; `capabilities(fake, "absent:latest") is None`.
  - `test_capabilities_propagates_other_errors`: `monkeypatch.setattr(fake, "show", <raises ResponseError("boom", status_code=500)>)`; `pytest.raises(ollama.ResponseError)`.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_llm.py -v` → FAIL (`AttributeError: module 'rag_eval.llm' has no attribute 'capabilities'`).
- [ ] **Step 3: Implement** `Client.show`, `capabilities` (`client.show(model).capabilities or []`, catching `ollama.ResponseError` with `status_code == 404` only), and `FakeOllama.show` (`ShowResponse(capabilities=…)`; pass `model_info=None` if pydantic requires the aliased field).
- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests/unit -v && uv run pyright` → all PASS, 0 errors (`ollama.Client` must still satisfy `llm.Client`).
- [ ] **Step 5: Commit.** `git commit -m "feat(llm): capabilities() over Ollama show"`

---

### Task 2: `embed_corpus(..., on_batch=None)`

**Files:**
- Modify: `backend/src/rag_eval/embeddings.py`
- Test: `backend/tests/integration/test_embeddings.py`

**Interfaces:**
- Produces: `embed_corpus(session: Session, client: llm.Client, model: str, on_batch: Callable[[int], None] | None = None) -> int`; `on_batch(done)` is called after each batch's `session.commit()` and log line, `done` = passages embedded so far by this call.

- [ ] **Step 1: Write the failing test** `test_on_batch_called_after_each_commit`: `seen = []`; `on_batch = lambda d: seen.append((d, stored(session, "fake")))`; `embed_corpus(session, FakeOllama(), "fake", on_batch=on_batch)`; `seen == [(64, 64), (128, 128), (192, 192), (223, 223)]`.
- [ ] **Step 2: Run to verify it fails.** `cd backend && uv run pytest tests/integration/test_embeddings.py -v` → FAIL (`TypeError: unexpected keyword argument 'on_batch'`).
- [ ] **Step 3: Implement** the parameter; update the docstring in one line. `main()` unchanged.
- [ ] **Step 4: Run to verify it passes.** Same command → all PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(embeddings): on_batch callback after each committed batch"`

---

### Task 3: `jobs` table, `Job` model, enqueue, claim, requeue, resume queries

**Files:**
- Create: `backend/migrations/versions/<rev>_jobs.py`, `backend/src/rag_eval/jobs.py`, `backend/tests/integration/test_jobs.py`
- Modify: `backend/src/rag_eval/models.py`, `backend/tests/integration/test_pipeline.py`

**Interfaces:**
- Consumes: `llm.capabilities` (Task 1); `pipeline.RunConfig`, `pipeline.prompt_versions()`.
- Produces:
  - `models.Job` — columns exactly as §5.2; `run: Mapped[Run] = relationship()`; `__table_args__` with `CheckConstraint("kind IN ('run')", name="jobs_kind")` and `CheckConstraint("status IN ('queued', 'running', 'done', 'failed')", name="jobs_status")`; `server_default="queued"` on `status`, `server_default="0"` on `done` and `total`, `server_default=func.now()` on `created_at`; `stage`, `error`, `started_at`, `finished_at` nullable.
  - In `rag_eval.jobs`: `config_of(run: Run) -> RunConfig`, `to_retrieve(session: Session, run: Run) -> list[int]`, `to_generate(session: Session, run: Run) -> list[RunResult]`, `enqueue_run(session: Session, client: llm.Client, subset: str, config: RunConfig) -> Job`, `claim(session: Session) -> Job | None`, `requeue(session: Session, job_id: int) -> Job`.

- [ ] **Step 1: Write the failing tests.** In `test_jobs.py`, `CONFIG = RunConfig("bge-m3", 3, "llama3.2", "v1", 4096)`; a `counts(session) -> tuple[int, int]` helper (`runs`, `jobs` row counts).
  - `test_enqueue_creates_run_and_queued_job`: `job = enqueue_run(session, FakeOllama(), "fixture", CONFIG)`; `job.kind == "run"`, `job.status == "queued"`, `(job.done, job.total) == (0, 0)`, `job.stage is None`; `config_of(job.run) == CONFIG`; `job.run.embedding_model == "bge-m3:latest"`; `job.run.subset_id` is the `fixture` subset's ID.
  - `test_enqueue_rejects` parametrized over `(subset, config, match)`: `"nope"` / `"nope"`; `prompt_version="v999"` / `"v999"`; `k=0` / `"k"`; `num_ctx=0` / `"num_ctx"`; `embedding_model="absent"` / `"absent:latest is not pulled"`; `generator="absent"` / same; `embedding_model="llama3.2"` / `"not an embedding model"`; `generator="bge-m3"` / `"not a generator"`. Each: `pytest.raises(ValueError, match=…)` and `counts(session)` unchanged. Build configs with `dataclasses.replace(CONFIG, …)`.
  - `test_enqueue_with_ollama_down_writes_nothing`: fake whose `show` raises `ConnectionError`; `pytest.raises(ConnectionError)`; counts unchanged.
  - `test_claim_order`: enqueue four jobs, set statuses `done`, `failed`, `queued`, `running` (oldest first), give the `running` one `started_at = T` (a fixed past `datetime` with `tzinfo=UTC`), flush; `claim` returns the `running` one with `started_at == T`; set it `done`; `claim` returns the `queued` one with `status == "running"` and `started_at` not `None`; set it `done`; `claim` returns `None`.
  - `test_requeue_refuses`: for each of `queued`, `running`, `done` → `pytest.raises(ValueError)`; `requeue(session, -1)` → `pytest.raises(ValueError, match="not found")`.
  - `test_requeue_clears_failure`: a `failed` job with `error="x"`, `finished_at=func.now()` → after `requeue`: `queued`, `error is None`, `finished_at is None`.
  - In `test_pipeline.py::test_resume_queries`: replace the two inline queries (and the comment) with `jobs.to_retrieve(session, run) == [3581]` and `[r.question_id for r in jobs.to_generate(session, run)] == [3830, 2744]`; drop now-unused imports.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_jobs.py tests/integration/test_pipeline.py -v` → FAIL (`ModuleNotFoundError: rag_eval.jobs`).
- [ ] **Step 3: Add `Job` to `models.py`.**
- [ ] **Step 4: Generate the migration.** `task db:migrate`, then `task db:revision MSG="jobs"`. Check: `down_revision = "bbb4beb2d177"`; both named `CheckConstraint`s present (add by hand if missing); the three server defaults; FK to `runs.id`; `downgrade` drops `jobs`. Rename to `<rev>_jobs.py` if needed; `uv run ruff format migrations`.
- [ ] **Step 5: Implement in `jobs.py`.**
  - `to_retrieve` / `to_generate`: the queries from `test_resume_queries` (`to_generate` selects `RunResult` entities).
  - `enqueue_run`: checks in §5.4's order, messages as §5.4; then `Run(subset_id=…, **asdict(config))`, `Job(kind="run", run=run)`, `session.add`, `flush`, return. No commit.
  - `claim`: `select(Job).where(Job.status.in_(("running", "queued"))).order_by((Job.status == "running").desc(), Job.id).limit(1).with_for_update(skip_locked=True)`; set `status`, `started_at = func.coalesce(Job.started_at, func.now())`; commit.
  - `requeue`: `session.get(Job, job_id)`; `None` → `ValueError(f"job {job_id} not found")`; not `failed` → `ValueError` naming the status; else clear and commit.
- [ ] **Step 6: Run to verify they pass.** `cd backend && uv run pytest tests/integration -v && uv run pyright` → all PASS (including `test_migrations.py`), 0 errors.
- [ ] **Step 7: Commit.** `git commit -m "feat(jobs): jobs table, enqueue with model checks, claim, requeue"`

---

### Task 4: `run_job` and `run_once`

**Files:**
- Modify: `backend/src/rag_eval/jobs.py`
- Test: `backend/tests/integration/test_jobs.py`

**Interfaces:**
- Consumes: Task 2's `on_batch`; Task 3's functions; `pipeline.warm_up`, `pipeline.retrieve`, `pipeline.generate`, `pipeline.passage_texts`; `embeddings.missing_count`.
- Produces: `class Stopped(Exception)`, `run_job(session: Session, client: llm.Client, job: Job, stop: threading.Event) -> None`, `run_once(session: Session, client: llm.Client, stop: threading.Event) -> bool`. Behavior exactly §5.4 (stages 1–4, `Stopped` → `queued` keeping stage/progress/`started_at`; `Exception` → `failed` with `traceback.format_exc()` and `finished_at`; success → `done`).

Test helpers in `test_jobs.py`: `label(call)` → `"warm_embed"` / `"warm_chat"` when `input`/`messages` is empty, else the call name; a `fail_on(fake, monkeypatch, name, n, exc, on=lambda: None)` wrapper that counts only calls with non-empty `input`/`messages`, runs `on()` on the n-th and raises `exc` if given (used for raising, killing and setting the stop event). Tests that target retrieve/generate call `embed_corpus(session, fake, "bge-m3")` before enqueuing so every non-empty embed is a query embed. Clear `fake.calls` after enqueuing. Simulate a new process before a second `run_once` with `session.rollback()`.

- [ ] **Step 1: Write the failing tests.**
  - `test_full_run`: fresh fake, enqueue, `run_once(session, fake, Event()) is True`; job `done`, `finished_at` set, `stage == "generate"`, `done == total == 10`; 223 `Embedding` rows for `bge-m3:latest`; 10 `RunResult` rows, all `answer is not None`; `[label(c) for c in fake.calls] == ["embed"] * 4 + ["warm_embed", "warm_chat"] + ["embed"] * 10 + ["warm_embed", "warm_chat"] + ["chat"] * 10`; every chat (warm-up included) has `options["num_ctx"] == 4096`; timed chats have `options["temperature"] == 0.0`. A second `run_once` → `False`.
  - `test_resume_after_failure_mid_generate`: `RuntimeError` on the 4th timed chat. `run_once` → `True`; job `failed`, `"RuntimeError" in job.error`, `finished_at` set; 10 rows, 3 answered. Snapshot `(question_id, answer, messages, gen_timings)` of the 3. `monkeypatch.undo()`, `requeue`, clear calls, `run_once` → `done`; snapshot rows unchanged; `[label(c) for c in fake.calls] == ["warm_embed", "warm_chat"] + ["chat"] * 7`.
  - `test_resume_after_kill_mid_retrieve`: `KeyboardInterrupt` on the 4th query embed; `pytest.raises(KeyboardInterrupt)` around `run_once`; job `running`, 3 rows. Undo, rollback, clear calls, `run_once` → `done`; labels `== ["warm_embed", "warm_chat"] + ["embed"] * 7 + ["warm_embed", "warm_chat"] + ["chat"] * 10`.
  - `test_stop_mid_generate`: `on=stop.set` on the 2nd timed chat, no exception. `run_once` → `True`; job `queued`, `stage == "generate"`, `done == 2`, `started_at` set; 2 answers. `stop.clear()`, `run_once` → `done`, 10 answers.
  - `test_stop_mid_embed`: no prior embedding; `on=stop.set` on the 1st embed batch. `run_once` → job `queued`, `stage == "embed"`, `(done, total) == (64, 223)`, 64 embeddings stored. Clear, `run_once` → `done`, 223 embeddings.
  - `test_failure_mid_embed_keeps_batches` (Review Focus 3): `RuntimeError` on the 2nd embed batch → job `failed`, `stage == "embed"`, `done == 64`, 64 embeddings. Undo, `requeue`, clear calls, `run_once` → `done`, 223 embeddings; the second attempt's embed batches have `len(input)` `[64, 64, 31]` (159 passages: it resumed from 64, not 0).
  - `test_k_larger_than_corpus_fails_job` (Review Focus 2): enqueue with `k=500` after embedding; `run_once` → job `failed`, `stage == "retrieve"`, `"k=500" in job.error`, 0 `RunResult` rows.
  - `test_complete_run_requeued_makes_no_calls` (Review Focus 4): full run, then set `status = "failed"` and commit, `requeue`, clear calls, `run_once` → `True`, job `done`, `fake.calls == []`.
- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_jobs.py -v` → new tests FAIL (`ImportError: cannot import name 'run_once'`).
- [ ] **Step 3: Implement `Stopped`, `run_job`, `run_once`** per §5.4. Load question texts with one query per stage (`{id: text}` for the subset); log every 10 items during retrieve and generate, plus claim/resume/stage-start/finish/stop/failure lines (logger `rag_eval.jobs`).
- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests/integration -v && uv run pyright` → all PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(jobs): run_job stages with per-item commits, stop and resume"`

---

### Task 5: `jobs` CLI and Taskfile

**Files:**
- Modify: `backend/src/rag_eval/jobs.py`, `backend/src/rag_eval/pipeline.py`, `backend/tests/unit/test_generate.py` (only if it imports `_positive`), `Taskfile.yml`

**Interfaces:**
- Consumes: `enqueue_run`, `requeue` (Task 3).
- Produces: `pipeline.positive(value: str) -> int` (renamed from `_positive`, used by both CLIs); `jobs.main()` with subcommands `run`, `list`, `retry` as §5.4; tasks `run`, `jobs`, `jobs:retry` as §5.6.

- [ ] **Step 1: Rename `_positive` → `positive`** in `pipeline.py` and every use (`grep -rn _positive backend`). `cd backend && uv run pytest tests/unit -v` → PASS.
- [ ] **Step 2: Implement `jobs.main()`.**
  - `run`: `--subset`, `--embed`, `--k` (`type=positive`), `--gen`, `--prompt` (`choices=prompt_versions()`), `--num-ctx` (`type=positive`, default 4096), all required except `--num-ctx`; `with Session(engine) as session, session.begin(): job = enqueue_run(...)`; print `run {job.run_id} queued (job {job.id})`. Catch `(ValueError, ConnectionError)` → `sys.exit(str(e))` (`ConnectionError` is what `ollama` raises when the server is down: Review Focus 5).
  - `list`: last 20 jobs by `id desc`, one line each as §5.4 (join `Run` and `Subset`); for `failed`, the last line of `error`. Print `no jobs` when empty.
  - `retry JOB` (`type=int`): `requeue`, print `job N queued`; `ValueError` → `sys.exit(str(e))`.
- [ ] **Step 3: Add the three tasks to `Taskfile.yml`** after `ask`, in the `ask` style (`dir: backend`, `requires`, `{{if .NUM_CTX}} --num-ctx {{.NUM_CTX}}{{end}}`); `run` runs `db:up` and `db:migrate`, the other two `db:up` only. `desc` lines show an example invocation.
- [ ] **Step 4: Smoke-check on the dev DB** (Ollama up). `task jobs` → prints `no jobs` or the list; `task jobs:retry JOB=999999` → exit 1, `job 999999 not found`; `task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=absent PROMPT=v1` → exit 1, `absent:latest is not pulled; run ollama pull absent:latest`; `task run SUBSET=dev-20 EMBED=qwen3.5:4b K=5 GEN=bge-m3 PROMPT=v1` → exit 1, not an embedding model; `task jobs` shows no new job. Don't enqueue a valid run yet (no worker runs jobs until Task 6; a queued job would be picked up then — fine, but not needed).
- [ ] **Step 5: `task check`** → green.
- [ ] **Step 6: Commit.** `git commit -m "feat(jobs): task run, task jobs, task jobs:retry"`

---

### Task 6: Worker process, Compose, CLAUDE.md

**Files:**
- Modify: `backend/src/rag_eval/worker.py`, `docker-compose.yml`, `CLAUDE.md`
- Delete: `backend/tests/unit/test_worker.py`
- Create: `backend/tests/integration/test_worker.py`

**Interfaces:**
- Consumes: `jobs.run_once` (Task 4), `llm.connect()`, `rag_eval.db.engine` (inside `main`).
- Produces: `worker.POLL_SECONDS = 2`, `worker.WORKER_LOCK: int` (any fixed bigint), `worker.try_worker_lock(conn: Connection) -> bool`, `worker.main()` exactly as §5.5. Log lines contain exactly `worker started`, `waiting for the worker lock`, `worker stopped`.

- [ ] **Step 1: Write the failing tests** in `integration/test_worker.py`. A `lock_engine` fixture: `create_engine(db_engine.url, poolclass=NullPool)`, disposed after the test. Subprocesses: `[sys.executable, "-m", "rag_eval.worker"]`, `stderr=PIPE, text=True`, `env=os.environ | {"OLLAMA_URL": "http://127.0.0.1:9"}` (never contacted; keeps the test off the real Ollama); `proc.kill()` in `finally`.
  - `test_worker_lock_is_exclusive(lock_engine)`: two connections; `try_worker_lock(a) is True`, `try_worker_lock(b) is False`; close `a`; `try_worker_lock(b) is True`.
  - `test_worker_exits_cleanly_on_signal(db_engine, sig)`, parametrized SIGTERM/SIGINT: `"worker started" in proc.stderr.readline()`; signal; `proc.wait(timeout=5) == 0`.
  - `test_worker_waits_for_lock(lock_engine)`: hold `try_worker_lock` on a `lock_engine` connection; read lines until one contains `waiting for the worker lock` (after one containing `worker started`); SIGTERM; `wait(timeout=5) == 0`.
- [ ] **Step 2: Delete `unit/test_worker.py`; run to verify the new tests fail.** `cd backend && uv run pytest tests/integration/test_worker.py -v` → FAIL (`ImportError: cannot import name 'try_worker_lock'`).
- [ ] **Step 3: Implement `worker.py`** per §5.5: lock connection via `engine.connect().execution_options(isolation_level="AUTOCOMMIT")`; `SELECT pg_try_advisory_lock(:k)`; per-iteration `lock_conn.execute(select(1))`; `with Session(engine) as session: claimed = jobs.run_once(session, client, stop)`; idle → `stop.wait(POLL_SECONDS)`.
- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests -v` (both tiers) → all PASS.
- [ ] **Step 5: Compose and docs.** `restart: unless-stopped` on `worker` in `docker-compose.yml` (no `stop_grace_period`). `CLAUDE.md`: the Architecture line and the three commands from §5.6.
- [ ] **Step 6: `task check`** → green.
- [ ] **Step 7: Commit.** `git commit -m "feat(worker): advisory-locked worker runs queued jobs"`

---

### Task 7: Acceptance (§7)

No code; fix in the owning task's files if anything fails, commit as `fix(...)`.

- [ ] **Step 1:** `task check && task test` → green.
- [ ] **Step 2:** `task db:migrate` on the dev DB applies the new revision (or reports it already at head).
- [ ] **Step 3: By hand, real Ollama, `bge-m3` fully embedded** (`task data:embed MODEL=bge-m3` first if not; ~3 h on CPU):
  - `task dev`; `task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1` prints a run ID; `task jobs` shows `retrieve` then `generate` progressing.
  - Save a file under `backend/src` mid-generate: the worker log shows the stop (or the kill) and the resume; the job ends `done`; `task db:shell` → `SELECT count(*) FROM run_results WHERE run_id = <id> AND answer IS NOT NULL` → 20.
  - With `task dev` running, `task up`: `docker compose logs worker` shows `waiting for the worker lock`. `task down`.
  - The two bad `task run` calls from Task 5 Step 4 still exit non-zero; `task jobs` shows no new job.
- [ ] **Step 4:** Report results to the user; don't merge (finishing-a-development-branch decides).
