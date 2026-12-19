# B3 `rag-pipeline` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The system under test: a run config, a `retrieve` and a `generate` stage plus `answer()` that composes them, versioned TOML prompts (`v1`), `runs` and `run_results` tables filled stage by stage, and `task ask` to answer one BioASQ question with real models.

**Architecture:** Everything lives in `rag_eval/pipeline.py`. `retrieve` (embed query, exact search, fetch texts) needs the DB; `generate` (render the prompt, one `llm.chat`) does not; neither warms up. `warm_up` is called by callers and uses the same `config.num_ctx` as `generate`. One `run_results` row per (run, question): the retrieve stage inserts it, the generate stage completes it; two check constraints keep the row coherent. B3 writes nothing to the tables outside tests; B4 does.

**Tech Stack:** Python 3.12, SQLAlchemy 2.1 (`ARRAY`, `Double`, `JSONB` from `sqlalchemy.dialects.postgresql`), Alembic, `tomllib` (stdlib), pytest, pyright, go-task, Postgres + pgvector.

**Spec:** `docs/superpowers/specs/2026-12-19-b3-rag-pipeline-design.md` (read it with this plan; § numbers refer to it).

## Global Constraints

- Branch `features/rag-pipeline` (already checked out), merged into `develop`.
- No new dependencies, no new `.env` keys, no model names in the Taskfile.
- No test calls the real Ollama (`FakeOllama` from `tests/fake_ollama.py` everywhere). Unit tests need no DB.
- Model names stored and compared in canonical form (`llm.canonical`: `bge-m3` → `bge-m3:latest`).
- `num_ctx` default 4096 (CLI). `temperature` default 0.0, a `RunConfig` field, not exposed by the CLI.
- Overflow rule, defined once: `context_overflow(n, num_ctx) = n is not None and n >= num_ctx - 1`.
- Stage functions never warm up. Errors from Ollama and the DB propagate; no retries.
- Migration `down_revision = "782387c5eb28"`. `tests/integration/test_migrations.py` passes unchanged.
- Test file basenames unique across tiers (no `__init__.py`): new files are `unit/test_generate.py`, `unit/test_prompts.py`, `integration/test_pipeline.py`.
- `pipeline.py` imports `rag_eval.db` only inside `main()` (unit tests import the module with an unroutable `DATABASE_URL`).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **`--k 0`, a negative `--k` or `--num-ctx`** on the CLI (the trust boundary, §5.4). Expected: argparse error, exit code 2, before any DB or Ollama call — not an answer built on zero passages, nor a Postgres `LIMIT` error. Pinned in Task 5 (`test_cli_rejects_non_positive_ints`).
2. **Two runs on the same subset.** Expected: run B's rows never make run A's remaining questions look done. Pinned in Task 4 (the resume test has a fully generated second run).
3. **A subset whose `position` order differs from question-ID order.** Expected: both resume queries return position order. Pinned in Task 4 (the resume test uses a subset with IDs in descending order).
4. **`Timings` with `None` fields** (embed has no `eval_*`, no `prompt_eval_ms`) stored as JSONB. Expected: `Timings(**row.embed_timings)` equals the original, `None` included. Pinned in Task 4 (round-trip test checks `embed_timings` as well as `gen_timings`).
5. **The model returns an empty answer** (`llm.chat` gives `""`). Expected: stored as `""`, counted as generated, never re-queued by resume. Pinned in Task 4 (the generated row in the resume test has `answer=""`).

---

### Task 1: Run config and versioned prompts

**Files:**
- Create: `backend/src/rag_eval/pipeline.py`, `backend/src/rag_eval/prompts/rag/v1.toml`
- Test: `backend/tests/unit/test_generate.py`, `backend/tests/unit/test_prompts.py`

**Interfaces:**
- Consumes: `llm.canonical(model: str) -> str`.
- Produces (`rag_eval.pipeline`):
  - `PROMPTS_DIR: Path = Path(__file__).parent / "prompts" / "rag"` (read at call time, so tests can monkeypatch it)
  - `@dataclass(frozen=True) class RunConfig`: `embedding_model: str`, `k: int`, `generator: str`, `prompt_version: str`, `num_ctx: int`, `temperature: float = 0.0` — exactly these names, in this order: Task 4 builds `Run(subset_id=…, **asdict(config))`.
  - `prompt_versions() -> list[str]`
  - `render(version: str, question: str, passages: list[str]) -> list[dict[str, str]]`

- [ ] **Step 1: Write `prompts/rag/v1.toml`** with exactly the three keys and text of spec §5.3 (`system`, `passage = "[{rank}] {text}"`, `user`). Wording may be tuned until merge (§9); every tuning re-pins the hash in Step 2's `RELEASED`.

- [ ] **Step 2: Write the failing tests.**
  - `test_prompts.py`:
    - `RELEASED = {"v1": "<sha256>"}` with the value from `sha256sum backend/src/rag_eval/prompts/rag/v1.toml`.
    - `test_released_prompts_are_frozen`: `{p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in PROMPTS_DIR.glob("*.toml")} == RELEASED`.
    - `test_released_prompts_render`: for each version in `RELEASED`, `tomllib.loads(...)` has keys `== {"system", "passage", "user"}`; `render(v, "Q?", ["alpha", "beta"])` has roles `["system", "user"]` and the user content contains `"Q?"`, `"alpha"`, `"beta"`.
  - `test_generate.py`:
    - `test_run_config_canonicalizes_models`: `RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)` → `embedding_model == "bge-m3:latest"`, `generator == "qwen3.5:4b"`, `temperature == 0.0`.
    - `test_render_v1`: `m1 = render("v1", "Is A B?", ["first p", "second p"])`, `m2 = render("v1", "Other?", ["x"])`; `[m["role"] for m in m1] == ["system", "user"]`; `m1[0]["content"] == tomllib.loads((PROMPTS_DIR / "v1.toml").read_text())["system"] == m2[0]["content"]`; in `u = m1[1]["content"]`: `u.index("[1] first p") < u.index("[2] second p") < u.index("Is A B?")`.
    - `test_render_keeps_braces`: question `"Is {x} } here?"`, passage `"a {rank} } b"` appear verbatim in the user content.
    - `test_render_rejects_unknown_version`: `render("v999", …)` and `render("../x", …)` raise `ValueError`.
    - `test_prompt_versions_sort_numerically`: `monkeypatch.setattr(pipeline, "PROMPTS_DIR", tmp_path)`, touch `v1.toml`, `v10.toml`, `v2.toml` → `["v1", "v2", "v10"]`.

- [ ] **Step 3: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_generate.py tests/unit/test_prompts.py -v` → FAIL (`ModuleNotFoundError: rag_eval.pipeline`).

- [ ] **Step 4: Implement** in `pipeline.py`:
  - `RunConfig.__post_init__`: `object.__setattr__` both model fields to `llm.canonical(...)`. No other validation.
  - `prompt_versions()`: stems of `PROMPTS_DIR.glob("*.toml")`, sorted by `int(stem[1:])`.
  - `render`: `ValueError` if `version not in prompt_versions()`; load with `tomllib` (no cache); system content unchanged; user = `p["user"].format(question=question, passages="\n\n".join(p["passage"].format(rank=i, text=t) for i, t in enumerate(passages, 1)))`.

- [ ] **Step 5: Run to verify they pass.** Command from Step 3 → PASS.

- [ ] **Step 6: Commit.** `git add backend/src/rag_eval/pipeline.py backend/src/rag_eval/prompts backend/tests/unit/test_generate.py backend/tests/unit/test_prompts.py && git commit -m "feat(pipeline): run config and versioned RAG prompts (v1)"`

---

### Task 2: `generate`, `warm_up`, overflow rule

**Files:**
- Modify: `backend/src/rag_eval/pipeline.py`
- Test: `backend/tests/unit/test_generate.py`

**Interfaces:**
- Consumes: Task 1's `RunConfig`, `render`; `llm.chat(client, model, messages, *, num_ctx, temperature) -> (str, Timings)`, `llm.warm_up_embedding(client, model)`, `llm.warm_up_chat(client, model, num_ctx)`, `llm.Client`, `llm.Timings`.
- Produces (`rag_eval.pipeline`):
  - `@dataclass(frozen=True) class Generation`: `messages: list[dict[str, str]]`, `answer: str`, `timings: llm.Timings`
  - `generate(client: llm.Client, config: RunConfig, question: str, passages: list[str]) -> Generation`
  - `warm_up(client: llm.Client, config: RunConfig) -> None`
  - `context_overflow(prompt_eval_count: int | None, num_ctx: int) -> bool`
  - `log = logging.getLogger(__name__)` (logger `rag_eval.pipeline`)

- [ ] **Step 1: Write the failing tests** (append to `test_generate.py`; `CONFIG = RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)`; "words" = `len(re.findall(r"\w+", s))`, the fake's rule):
  - `test_generate_sends_rendered_prompt_with_config_options`: `g = generate(fake, CONFIG, "Q?", ["p one", "p two"])`; `[("chat", kw)] = fake.calls`; `kw["model"] == "qwen3.5:4b"`; `kw["messages"] == render("v1", "Q?", ["p one", "p two"]) == g.messages`; `kw["options"] == {"num_ctx": 4096, "temperature": 0.0}`; `g.answer == "fake answer"`; `g.timings.prompt_eval_count == sum(words(m["content"]) for m in g.messages)`; `g.timings.eval_count == 2`.
  - `test_context_overflow_threshold`: parametrize `(None, 4096, False)`, `(4094, 4096, False)`, `(4095, 4096, True)`, `(5000, 4096, True)`.
  - `test_generate_warns_on_overflow`: `caplog.at_level(logging.WARNING, logger="rag_eval.pipeline")`; `generate` with `replace(CONFIG, num_ctx=10)` → exactly one WARNING record, its message contains `"10"` and the prompt token count; same call with `CONFIG` → no WARNING. (`dataclasses.replace` re-runs `__post_init__`; canonical names are idempotent.)
  - `test_warm_up_matches_timed_call`: `warm_up(fake, CONFIG)` then `generate(fake, CONFIG, "Q?", ["p"])`; call names `== ["embed", "chat", "chat"]`; call 0: `model == "bge-m3:latest"`, `input == []`; call 1: `model == "qwen3.5:4b"`, `messages == []`; `calls[1]["options"]["num_ctx"] == calls[2]["options"]["num_ctx"] == 4096`.

- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_generate.py -v` → the new tests FAIL (`ImportError: cannot import name 'generate'`).

- [ ] **Step 3: Implement** per spec §5.4: `generate` = render → `llm.chat` with `config.generator`, `num_ctx`, `temperature` → `log.warning` with `prompt_eval_count` and `num_ctx` when `context_overflow` → `Generation`. `warm_up` = `warm_up_embedding(config.embedding_model)` then `warm_up_chat(config.generator, config.num_ctx)`.

- [ ] **Step 4: Run to verify they pass.** `cd backend && uv run pytest tests/unit -v` → all PASS.

- [ ] **Step 5: Commit.** `git commit -m "feat(pipeline): generate stage, warm-up, context overflow rule"` (with the two files).

---

### Task 3: `retrieve`, `passage_texts`, `answer`

**Files:**
- Modify: `backend/src/rag_eval/pipeline.py`
- Test: `backend/tests/integration/test_pipeline.py`

**Interfaces:**
- Consumes: `embeddings.embed_query(client, model, text) -> (list[float], Timings)`, `embeddings.search(session, model, vector, k) -> list[Hit]`, `embeddings.Hit(passage_id, score)`, `embeddings.embed_corpus(session, client, model)`; `models.Passage`; Task 2's `generate`.
- Produces (`rag_eval.pipeline`):
  - `@dataclass(frozen=True) class Retrieval`: `hits: list[Hit]`, `texts: list[str]`, `embed_timings: llm.Timings`, `search_ms: float`
  - `passage_texts(session: Session, ids: list[int]) -> list[str]`
  - `retrieve(session: Session, client: llm.Client, config: RunConfig, question: str) -> Retrieval`
  - `answer(session: Session, client: llm.Client, config: RunConfig, question: str) -> tuple[Retrieval, Generation]`

- [ ] **Step 1: Write the failing tests** in `test_pipeline.py`. Function-scoped fixture `fake` = `FakeOllama()` after `embed_corpus(session, it, "bge-m3")` (§9: a wider scope leaks past the savepoint rollback). `CONFIG` as in Task 2. `Q = session.get(Question, 2565).question`.
  - `test_retrieve_matches_search_order`: `r = retrieve(session, fake, CONFIG, Q)`; `vec, t = embed_query(fake, "bge-m3", Q)`; `r.hits == search(session, "bge-m3", vec, 5)`; `r.hits[0].passage_id == 26902850`; `r.texts == [session.get(Passage, h.passage_id).text for h in r.hits]`; `replace(r.embed_timings, wall_ms=0) == replace(t, wall_ms=0)`; `r.search_ms >= 0`.
  - `test_retrieve_without_embeddings_raises`: `retrieve` with `replace(CONFIG, embedding_model="absent")` → `ValueError`.
  - `test_passage_texts_keeps_given_order`: two fixture passage IDs in descending order → their texts in that order; `[26902850, -1]` → `KeyError`.
  - `test_answer_end_to_end`: `r, g = answer(session, fake, CONFIG, Q)`; `g.messages[1]["content"]` contains `f"[1] {r.texts[0]}"` and it precedes `"[2] "`; `g.answer == "fake answer"`.

- [ ] **Step 2: Run to verify they fail.** `task db:up`, then `cd backend && uv run pytest tests/integration/test_pipeline.py -v` → FAIL (`ImportError: cannot import name 'retrieve'`).

- [ ] **Step 3: Implement** per spec §5.4: `passage_texts` = one `SELECT id, text … WHERE id IN/ANY(ids)`, returned in `ids` order (a dict lookup gives the `KeyError`). `retrieve`: `search_ms` = `time.perf_counter()` around `search` only, in ms; `ValueError` naming the model, `len(hits)` and `k` when `len(hits) < config.k`; then `passage_texts`. `answer` = `retrieve` then `generate(…, r.texts)`, no warm-up.

- [ ] **Step 4: Run to verify they pass.** Command from Step 2 → PASS.

- [ ] **Step 5: Commit.** `git commit -m "feat(pipeline): retrieve stage and answer()"` (with the two files).

---

### Task 4: `runs` and `run_results` tables

**Files:**
- Modify: `backend/src/rag_eval/models.py`
- Create: `backend/migrations/versions/<rev>_runs.py`
- Test: `backend/tests/integration/test_pipeline.py`

**Interfaces:**
- Consumes: Task 3's `answer`; `models.Subset`, `models.SubsetQuestion`; `data.create_subset(session, name, question_ids)` (positions from 0).
- Produces (`rag_eval.models`), columns and types per spec §5.2:
  - `Run` (`runs`): `id` int PK, `subset_id` FK `subsets.id`, `embedding_model: str` (Text), `k: int`, `generator: str` (Text), `prompt_version: str` (Text), `num_ctx: int`, `temperature: float` (`Double`), `created_at` (`DateTime(timezone=True)`, `server_default=func.now()`); all NOT NULL.
  - `RunResult` (`run_results`): PK `run_id` (FK `runs.id`) + `question_id` (`BigInteger`, FK `questions.id`); `passage_ids: list[int]` (`ARRAY(BigInteger)`), `scores: list[float]` (`ARRAY(Double)`), `embed_timings: dict[str, Any]` (`JSONB`), `search_ms: float` (`Double`), all NOT NULL; `messages: list[dict[str, str]] | None` and `gen_timings: dict[str, Any] | None` (`JSONB(none_as_null=True)`), `answer: str | None` (Text).
  - `RunResult.__table_args__`: `CheckConstraint("cardinality(passage_ids) = cardinality(scores)", name="run_results_arrays_same_length")`, `CheckConstraint("(answer IS NULL) = (messages IS NULL) AND (answer IS NULL) = (gen_timings IS NULL)", name="run_results_generation_all_or_none")`.
  - No unique constraint on `runs`, no cascade, no extra index.
  - Writing (B4's pattern, used here by the tests): `Run(subset_id=…, **asdict(config))`; `RunResult(…, passage_ids=[h.passage_id for h in r.hits], scores=[h.score for h in r.hits], embed_timings=asdict(r.embed_timings), search_ms=r.search_ms)`, later `messages=g.messages, answer=g.answer, gen_timings=asdict(g.timings)`.

- [ ] **Step 1: Write the failing tests** (append to `test_pipeline.py`; `sid` = id of subset `fixture`):
  - `test_result_row_filled_in_two_stages`: `r, g = answer(...)` for 2565; add `Run(subset_id=sid, **asdict(CONFIG))` and a retrieval-only `RunResult`; `flush` (passes the all-or-none check only if `None` became SQL NULL); set the three generation fields; `flush`; `session.expire_all()`; reload by `session.get(RunResult, (run.id, 2565))`: `Timings(**row.gen_timings) == g.timings`, `Timings(**row.embed_timings) == r.embed_timings` (None fields survive), `row.messages == g.messages`, `row.passage_ids` and `row.scores` equal the hits' (exact floats).
  - `test_arrays_of_different_length_rejected`: `passage_ids=[1, 2]`, `scores=[0.5]` → `IntegrityError` on `flush`.
  - `test_partial_generation_rejected`: `answer="x"`, `messages=[...]`, `gen_timings=None` → `IntegrityError` on `flush`.
  - `test_resume_queries`: `create_subset(session, "resume", [4388, 3830, 3581, 2744])` (positions ≠ ID order); run A on it has rows for 4388 (generated, `answer=""`) and 3830 (retrieval only); run B on the same subset has all four rows generated. Rows may use dummy arrays and `embed_timings={}`. In the test, the two queries B4 will use:
    ```python
    to_retrieve = select(SubsetQuestion.question_id).where(
        SubsetQuestion.subset_id == run.subset_id,
        ~exists().where(RunResult.run_id == run.id, RunResult.question_id == SubsetQuestion.question_id),
    ).order_by(SubsetQuestion.position)
    to_generate = (
        select(RunResult.question_id)
        .join(SubsetQuestion, (SubsetQuestion.subset_id == run.subset_id) & (SubsetQuestion.question_id == RunResult.question_id))
        .where(RunResult.run_id == run.id, RunResult.answer.is_(None))
        .order_by(SubsetQuestion.position)
    )
    ```
    For run A: `to_retrieve` → `[3581, 2744]`, `to_generate` → `[3830]`.

- [ ] **Step 2: Run to verify they fail.** `cd backend && uv run pytest tests/integration/test_pipeline.py -v` → the new tests FAIL (`ImportError: cannot import name 'Run'`).

- [ ] **Step 3: Add `Run` and `RunResult`** to `models.py` per the Interfaces block.

- [ ] **Step 4: Generate the migration.** Dev DB at head (`task db:migrate`), then `task db:revision MSG="runs"`. Check the generated file: `down_revision = "782387c5eb28"`; both tables with the column types above; `server_default=sa.text("now()")`; both named `CheckConstraint`s (add them by hand if autogenerate left them out: `alembic check` doesn't compare check constraints, Step 5's constraint tests do); `downgrade` drops `run_results` then `runs`. Rename the file to `<rev>_runs.py` if needed; `uv run ruff format migrations`.

- [ ] **Step 5: Run to verify they pass.** `cd backend && uv run pytest tests/integration -v` → all PASS, `test_migrations.py` unchanged. If `alembic check` reports a false type diff on `ARRAY(Double)` or `JSONB`, fix it in `migrations/env.py`, never by changing the column types (§8).

- [ ] **Step 6: Commit.** `git commit -m "feat(models): runs and run_results tables"` (models, migration, test).

---

### Task 5: `task ask` CLI and CLAUDE.md

**Files:**
- Modify: `backend/src/rag_eval/pipeline.py`, `Taskfile.yml`, `CLAUDE.md`
- Test: `backend/tests/unit/test_generate.py`

**Interfaces:**
- Consumes: everything above; `models.Question`, `models.Embedding`, `models.Passage`; `llm.connect()`; `rag_eval.db.engine` (imported inside `main`).
- Produces: `main() -> None`, run as `python -m rag_eval.pipeline QUESTION_ID --embed M --k N --gen M --prompt V [--num-ctx 4096]` (`if __name__ == "__main__": main()`).

- [ ] **Step 1: Write the failing test** (`test_generate.py`): `test_cli_rejects_non_positive_ints`, parametrized over `--k 0`, `--k -1`, `--num-ctx 0` (other args valid: `2565 --embed bge-m3 --k 5 --gen qwen3.5:4b --prompt v1`); `monkeypatch.setattr(sys, "argv", ["pipeline", *args])`; `pytest.raises(SystemExit)` with `.value.code == 2`.

- [ ] **Step 2: Run to verify it fails.** `cd backend && uv run pytest tests/unit/test_generate.py -k cli -v` → FAIL (`ImportError: cannot import name 'main'`).

- [ ] **Step 3: Implement `main()`** per spec §5.4 CLI, in this order:
  1. argparse (`prog="python -m rag_eval.pipeline"`): `question_id` int; `--embed`, `--gen`, `--prompt` required str; `--k` required and `--num-ctx` default 4096, both through one `positive` type (`int`, `argparse.ArgumentTypeError` below 1). Parse before any import of `rag_eval.db`.
  2. `logging.basicConfig(level=logging.INFO)`; `RunConfig(...)`; `Session(engine)`; `llm.connect()`.
  3. Missing question → `sys.exit(f"question {id} not found")`.
  4. Embedding guard: count `Embedding` rows for `config.embedding_model` vs count of `Passage`; if lower, `sys.exit(f"{model}: {n}/{total} passages embedded; run task data:embed MODEL=…")` — before warm-up.
  5. `warm_up`, then `answer`.
  6. Print: question ID and text; reference answer; one line per hit `rank  passage_id  score  ✓` (✓ when in `relevant_passage_ids`); relevant IDs not retrieved; the answer; one timings line (embed wall ms, search ms, generation wall ms, prompt tokens and ms, eval tokens and ms, load ms of both models); `⚠ context overflow (prompt_eval_count/num_ctx)` when `context_overflow` fires. No messages, no tokens/s, no DB writes.

- [ ] **Step 4: Run to verify it passes.** `cd backend && uv run pytest tests/unit -v` → all PASS.

- [ ] **Step 5: Taskfile.** Add `ask` (desc `Answer one question with real models (task ask Q=2565 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1 [NUM_CTX=4096])`, `dir: backend`, `requires: vars: [Q, EMBED, K, GEN, PROMPT]`, `cmds`: `task: db:up`, then `uv run python -m rag_eval.pipeline {{.Q}} --embed {{.EMBED}} --k {{.K}} --gen {{.GEN}} --prompt {{.PROMPT}}{{if .NUM_CTX}} --num-ctx {{.NUM_CTX}}{{end}}`). Place it after `data:embed`.

- [ ] **Step 6: CLAUDE.md.** In "RAG pipeline", replace the line `` Narrow interface: `answer(question, config) -> (answer, retrieved_chunks, timings)`. `` with the three signatures — `retrieve(session, client, config, question) -> Retrieval`, `generate(client, config, question, passages) -> Generation`, `answer(session, client, config, question) -> (Retrieval, Generation)` — and one sentence: B4 runs `retrieve` over the whole subset, stores, then `generate`, so the stages are public; callers warm up with `warm_up(client, config)`. Keep "Nothing else reaches into pipeline internals."

- [ ] **Step 7: Gates.** `task check` → clean. `task test` → unit + integration PASS.

- [ ] **Step 8: Manual acceptance (spec §7; real Ollama).**
  - `task db:migrate` applies the new revision on the dev DB.
  - `task ask Q=2565 EMBED=nomic-embed-text K=5 GEN=qwen3.5:4b PROMPT=v1` (or `bge-m3` while partly embedded) → exits non-zero with the guard message.
  - Precondition: `bge-m3` fully embedded (`task data:embed MODEL=bge-m3`, ~3 h on the CPU; ask the user before starting it). Then `task ask Q=<a dev-20 question> EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1` → retrieved passages with ✓ on relevant ones, an answer, a small `load_ms` for both models, no overflow line.
  - If v1's wording was tuned after these runs, re-pin `RELEASED` (Task 1) in the same commit.

- [ ] **Step 9: Commit.** `git commit -m "feat(pipeline): task ask CLI; CLAUDE.md pipeline interface"` (pipeline, test, Taskfile, CLAUDE.md).
