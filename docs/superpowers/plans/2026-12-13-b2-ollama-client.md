# B2 `ollama-client` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One thin wrapper over the official `ollama` client (embed, chat, warm-up, list, timings), a deterministic fake of `ollama.Client` for every test, an `embeddings` table with pgvector, resumable per-model corpus embedding, and exact cosine search.

**Architecture:** `rag_eval/llm.py` maps our calls onto `ollama.Client` and returns `Timings` in ms; the client is always a plain first parameter, built only by `connect()` at entry points. `rag_eval/embeddings.py` owns model-name canonicalization, per-model task prefixes, `embed_corpus` (the DB is the checkpoint: next 64 missing passages, commit per batch), `embed_query` and `search`. `tests/fake_ollama.py` replaces `ollama.Client` (not our wrapper), so every wrapper line runs in tests.

**Tech Stack:** Python 3.12, `ollama` 0.6.5, `pgvector` 0.5.1 (`pgvector.sqlalchemy.Vector`), SQLAlchemy 2, Alembic, psycopg 3, pytest, pyright, go-task, Postgres 17 + pgvector 0.8.7.

**Spec:** `docs/superpowers/specs/2026-12-13-b2-ollama-client-design.md` (read it with this plan; § numbers refer to it).

## Global Constraints

- Every client call sends `keep_alive=KEEP_ALIVE`, `KEEP_ALIVE = "30m"`.
- `chat` always sends `think=False`, `stream=False`, `options={"num_ctx": num_ctx, "temperature": temperature}`; `num_ctx` and `temperature` are required keyword args.
- `embed` never sends `num_ctx` or `truncate`.
- `connect()` = `ollama.Client(host=os.environ["OLLAMA_URL"], timeout=300)`. No new `.env` keys.
- `Timings` fields are ms floats (`ns / 1e6`), `None` when Ollama omits the field; `wall_ms` from `time.perf_counter()`.
- No retries; `ollama.ResponseError` and `httpx` timeouts propagate.
- `BATCH_SIZE = 64`. `PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}`, keyed by model name without tag.
- Stored model key is always `canonical(model)` (`bge-m3` → `bge-m3:latest`; tagged names unchanged).
- Search score = `1 - (embedding <=> query)`; order by distance, then `passage_id`. No index besides the PK.
- `embeddings`: `model text`, `passage_id bigint FK → passages.id`, `embedding vector` (no dimension), all NOT NULL, PK `(model, passage_id)`. `down_revision = "d29ee56f69a0"`.
- Modules are `llm.py` and `embeddings.py`; nothing named `ollama.py`.
- No test reaches the real Ollama. Unit tests need no DB.
- `ollama` and `pgvector` go in `[project].dependencies` (they ship in the image).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Untagged and tagged name for the same model** (`fake` then `fake:latest`). Expected: the second call embeds 0, no second 3-hour run. Pinned in Task 3 (`test_tagged_and_untagged_names_share_rows`).
2. **Ollama returns fewer vectors than texts.** Expected: `embed_corpus` raises and stores nothing from that batch, never a shifted passage↔vector pairing. Pinned in Task 3 (`test_short_embed_response_stores_nothing`).
3. **Ctrl-C mid-run** (`KeyboardInterrupt`, not an ordinary exception). Expected: committed batches stay, the next call resumes. Pinned in Task 3 (the resume test raises `KeyboardInterrupt`).
4. **Search for a model that was never embedded.** Expected: `[]`, not an error. Pinned in Task 3 (`test_search_unknown_model_is_empty`).
5. **`k` larger than the stored rows.** Expected: every row, ranked, no error. Pinned in Task 3 (`test_ties_ordered_by_passage_id`, which uses k=10 over 3 rows).

---

### Task 1: `llm.py` wrapper and `FakeOllama`

**Files:**
- Modify: `backend/pyproject.toml` (deps; `[tool.pytest.ini_options] pythonpath = ["tests"]`; `[tool.pyright] extraPaths = ["tests"]`), `backend/uv.lock`
- Create: `backend/src/rag_eval/llm.py`, `backend/tests/fake_ollama.py`
- Test: `backend/tests/unit/test_llm.py`, `backend/tests/unit/test_prefixes.py` (fake_vector tests; Task 3 adds to it)

**Interfaces:**
- Produces (`rag_eval.llm`):
  - `KEEP_ALIVE: str = "30m"`
  - `class Client(Protocol)` — keyword-only, only what the wrapper passes:
    ```python
    def embed(self, *, model: str, input: Sequence[str], keep_alive: str) -> ollama.EmbedResponse: ...
    def chat(self, *, model: str, messages: Sequence[Mapping[str, str]], think: bool | None = None,
             stream: Literal[False] = False, options: Mapping[str, Any] | None = None,
             keep_alive: str | None = None) -> ollama.ChatResponse: ...
    def list(self) -> ollama.ListResponse: ...
    ```
  - `@dataclass(frozen=True) class Timings`: `wall_ms: float`, `total_ms`, `load_ms`, `prompt_eval_ms: float | None`, `prompt_eval_count: int | None`, `eval_ms: float | None`, `eval_count: int | None` (spec §5.3, that order).
  - `connect() -> ollama.Client`
  - `embed(client: Client, model: str, texts: list[str]) -> tuple[list[list[float]], Timings]`
  - `chat(client: Client, model: str, messages: list[dict[str, str]], *, num_ctx: int, temperature: float) -> tuple[str, Timings]`
  - `warm_up_embedding(client: Client, model: str) -> None`
  - `warm_up_chat(client: Client, model: str, num_ctx: int) -> None`
  - `list_models(client: Client) -> list[str]`
- Produces (`tests/fake_ollama.py`, importable as `from fake_ollama import FakeOllama, fake_vector`):
  - `fake_vector(text: str, dim: int) -> list[float]`
  - `FakeOllama(dim: int = 256, reply: str = "fake answer", models: list[str] | None = None)`; default models `["bge-m3:latest", "nomic-embed-text:latest", "llama3.2:latest"]`.
  - `.calls: list[tuple[str, dict[str, Any]]]` — `(method name, dict of every parameter received, None included)`, in order.
  - `.embed(...)`, `.chat(...)`, `.list()` with the same parameter names as `ollama.Client` 0.6.5, returning real `ollama.EmbedResponse` / `ChatResponse` / `ListResponse`.
  - Deterministic numbers (tests below depend on them; "words" = `re.findall(r"\w+", text)`, all lengths):
    - embed: `load_duration = 1_000_000`, `total_duration = load + 1_000_000 × words in all inputs`, `prompt_eval_count = words`; no `prompt_eval_duration`/`eval_*`.
    - chat with messages: `load_duration = 1_000_000`, `prompt_eval_count` = words in all message contents, `prompt_eval_duration = 1_000_000 × that`, `eval_count` = words in `reply`, `eval_duration = 2_000_000 × that`, `total_duration` = load + prompt_eval + eval, `done_reason="stop"`.
    - chat with `messages=[]`: content `""`, `done_reason="load"`, `total_duration = load_duration = 1_000_000`, counts `None`.

- [ ] **Step 1: Dependencies and test wiring.** In `backend/`: `uv add ollama pgvector` (expect `ollama>=0.6.5`, `pgvector>=0.5.1` in `[project].dependencies`). Add `pythonpath = ["tests"]` to `[tool.pytest.ini_options]` and `extraPaths = ["tests"]` to `[tool.pyright]`.

- [ ] **Step 2: Write the failing tests.** `tests/unit/test_llm.py`:

```python
def test_chat_sends_fixed_options_and_returns_reply():
    fake = FakeOllama(reply="fake answer")
    reply, t = llm.chat(fake, "m", [{"role": "user", "content": "one two three"}], num_ctx=4096, temperature=0.0)
    assert reply == "fake answer"
    name, kw = fake.calls[-1]
    assert name == "chat"
    assert kw["think"] is False and kw["stream"] is False and kw["keep_alive"] == "30m"
    assert kw["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert (t.load_ms, t.prompt_eval_ms, t.prompt_eval_count, t.eval_ms, t.eval_count, t.total_ms) == (1.0, 3.0, 3, 4.0, 2, 8.0)
    assert t.wall_ms >= 0

def test_embed_returns_one_vector_per_text_in_order_and_ms_timings():
    fake = FakeOllama(dim=32)
    vectors, t = llm.embed(fake, "m", ["alpha beta", "gamma"])
    assert vectors == [fake_vector("alpha beta", 32), fake_vector("gamma", 32)]
    assert fake.calls[-1][1]["keep_alive"] == "30m"
    assert (t.total_ms, t.load_ms, t.prompt_eval_count) == (4.0, 1.0, 3)
    assert (t.prompt_eval_ms, t.eval_ms, t.eval_count) == (None, None, None)

def test_warm_up_chat_loads_with_given_num_ctx():
    # calls[-1] == ("chat", kw) with kw["messages"] == [], kw["options"] == {"num_ctx": 2048}, kw["keep_alive"] == "30m"

def test_warm_up_embedding_loads_with_empty_input():
    # calls[-1] == ("embed", kw) with kw["input"] == [], kw["keep_alive"] == "30m"

def test_list_models_returns_names():
    assert llm.list_models(FakeOllama(models=["a:latest", "b:1"])) == ["a:latest", "b:1"]

def test_connect_uses_ollama_url(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.test:1234")
    client = llm.connect()
    assert str(client._client.base_url).startswith("http://ollama.test:1234")
    assert client._client.timeout.read == 300
```

`tests/unit/test_prefixes.py` (fake_vector part):
- `test_fake_vector_is_deterministic`: two calls on the same text equal; length == `dim`.
- `test_fake_vector_ignores_short_words`: `fake_vector("the cat sat", 64) == fake_vector("", 64)`; `fake_vector("glioma the", 64) == fake_vector("glioma", 64)`.
- `test_fake_vector_never_all_zeros`: `fake_vector("", 8) == [1.0] + [0.0] * 7`; `any(fake_vector("a b c", 8))`.

- [ ] **Step 3: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_llm.py tests/unit/test_prefixes.py -v` → FAIL (`ModuleNotFoundError: rag_eval.llm` / `fake_ollama`).

- [ ] **Step 4: Implement `tests/fake_ollama.py`.** `fake_vector` per spec §5.5, with these exact choices (search results in Task 3 depend on them): tokens `re.findall(r"\w+", text.lower())` with `len(w) >= 5`; `h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big")`; slot `h % dim` gets `+1.0` if `(h >> 32) & 1` else `-1.0`; no words → slot 0 = 1.0; no normalization. `FakeOllama` numbers as in Interfaces. In the class body, define `list` last (or annotate with `builtins.list`): a method named `list` shadows the builtin in later class-scope annotations.

- [ ] **Step 5: Implement `rag_eval/llm.py`** per spec §5.3 and the Interfaces block. One private `_timings(response, wall_ms) -> Timings` converts each optional ns field. `chat` returns `response.message.content or ""`. `warm_up_chat` sends only `model`, `messages=[]`, `options={"num_ctx": num_ctx}`, `keep_alive`; `warm_up_embedding` sends `model`, `input=[]`, `keep_alive`.

- [ ] **Step 6: Run to verify they pass.** Same command → all PASS.

- [ ] **Step 7: Typecheck the Protocol.** `cd backend && uv run pyright` → 0 errors. The tests pass `FakeOllama` where `Client` is expected, so this checks the fake; Task 4's CLI passes `connect()`'s `ollama.Client` to `embed_corpus`, which checks the real one. If pyright rejects `ollama.Client` or `FakeOllama` against `Client`, apply spec §8's fallback: type the parameter as `ollama.Client` and make `FakeOllama(ollama.Client)` a subclass that never calls `super().__init__`.

- [ ] **Step 8: Commit.**

```bash
git add backend/pyproject.toml backend/uv.lock backend/src/rag_eval/llm.py backend/tests/fake_ollama.py backend/tests/unit/test_llm.py backend/tests/unit/test_prefixes.py
git commit -m "feat(llm): ollama wrapper with timings, warm-up, deterministic fake client"
```

---

### Task 2: `embeddings` table and migration

**Files:**
- Modify: `backend/src/rag_eval/models.py` (+ `Embedding`)
- Create: `backend/migrations/versions/<rev>_embeddings.py`
- Test: `backend/tests/integration/test_migrations.py` (unchanged; it is the test)

**Interfaces:**
- Produces (`rag_eval.models`): `Embedding` (`__tablename__ = "embeddings"`): `model: Mapped[str]` (`Text`, PK), `passage_id: Mapped[int]` (`BigInteger`, `ForeignKey("passages.id")`, PK), `embedding: Mapped[list[float]] = mapped_column(Vector())` (`from pgvector.sqlalchemy import Vector`).

- [ ] **Step 1: Add the model** (Interfaces). No relationships.

- [ ] **Step 2: Run to verify it fails.** `task db:up`, then `cd backend && uv run pytest tests/integration/test_migrations.py -v` → FAIL: `alembic check` reports the new `embeddings` table (and the conftest's `upgrade head` builds no `embeddings`).

- [ ] **Step 3: Generate and tidy the revision.** `task db:migrate && task db:revision MSG="embeddings"`. Then by hand (spec §5.2):
  - `import pgvector.sqlalchemy` at the top; column type `pgvector.sqlalchemy.vector.VECTOR()` (whatever autogenerate rendered, make sure it imports).
  - `upgrade`: `op.execute("CREATE EXTENSION IF NOT EXISTS vector")` before `create_table`.
  - `downgrade`: `drop_table("embeddings")`, then `op.execute("DROP EXTENSION IF EXISTS vector")`.
  - `down_revision = "d29ee56f69a0"`; drop the autogenerate comments.

- [ ] **Step 4: Run to verify it passes.** `cd backend && uv run pytest tests/integration -v` → all PASS (including the unchanged B1 tests). If `alembic check` reports a false type diff on `vector`, fix it in `migrations/env.py` (a `compare_type` hook that ignores `vector`), never by giving the column a dimension (spec §8).

- [ ] **Step 5: Check the dev DB.** `task db:migrate`; `task db:shell` → `\dx` lists `vector`; `\d embeddings` shows `embedding vector not null`, PK `(model, passage_id)`, FK to `passages`.

- [ ] **Step 6: Commit.**

```bash
git add backend/src/rag_eval/models.py backend/migrations/versions
git commit -m "feat(db): embeddings table with untyped pgvector column"
```

---

### Task 3: `embeddings.py` — names, prefixes, corpus embedding, search

**Files:**
- Create: `backend/src/rag_eval/embeddings.py`
- Test: `backend/tests/unit/test_prefixes.py` (extend), `backend/tests/integration/test_embeddings.py`

**Interfaces:**
- Consumes: `llm.embed`, `llm.Client`, `llm.Timings` (Task 1); `Embedding`, `Passage` (Task 2 / B1); `FakeOllama`, `fake_vector` (Task 1); integration `session` fixture (B1, fixture loaded: 10 questions, 223 passages).
- Produces (`rag_eval.embeddings`):
  - `BATCH_SIZE = 64`, `PREFIXES` (Global Constraints, with the two-line comment from spec §5.4)
  - `class Hit(NamedTuple)`: `passage_id: int`, `score: float`
  - `canonical(model: str) -> str` — `model if ":" in model else f"{model}:latest"`
  - `prefixes(model: str) -> tuple[str, str]` — `(query, document)` for `canonical(model)` without its tag; `("", "")` when absent
  - `embed_corpus(session: Session, client: llm.Client, model: str) -> int`
  - `embed_query(client: llm.Client, model: str, text: str) -> tuple[list[float], llm.Timings]`
  - `search(session: Session, model: str, vector: Sequence[float], k: int) -> list[Hit]`
  - Every client call and every stored/queried `model` value uses `canonical(model)`.

- [ ] **Step 1: Write the failing unit tests** (append to `tests/unit/test_prefixes.py`):
  - `test_canonical`: `canonical("bge-m3") == "bge-m3:latest"`; `canonical("qwen3.5:4b") == "qwen3.5:4b"`.
  - `test_prefixes`: `prefixes("nomic-embed-text") == prefixes("nomic-embed-text:v1.5") == ("search_query: ", "search_document: ")`; `prefixes("bge-m3") == prefixes("unknown:7b") == ("", "")`.
  - `test_embed_query_sends_prefixed_text`: with `fake = FakeOllama()`, `embed_query(fake, "nomic-embed-text", "q")` → `fake.calls[-1][1]` has `model == "nomic-embed-text:latest"`, `input == ["search_query: q"]`; returned vector `== fake_vector("search_query: q", 256)`. With `"bge-m3"` → `input == ["q"]`, `model == "bge-m3:latest"`.

- [ ] **Step 2: Write the failing integration tests** in `tests/integration/test_embeddings.py`. Helper: `embed_calls(fake) = [kw for name, kw in fake.calls if name == "embed"]`; `stored(session, model) = count of Embedding rows with model == canonical(model)`.
  - `test_embed_corpus_embeds_fixture_in_batches_then_nothing`: `embed_corpus(session, fake, "fake") == 223`; 4 embed calls with input lengths `[64, 64, 64, 31]`; `stored == 223`; second call returns 0 and adds no embed call.
  - `test_embed_corpus_resumes_after_interrupt`: wrap `fake.embed` so the 2nd call raises `KeyboardInterrupt`; `pytest.raises(KeyboardInterrupt)`; `stored == 64`; restore and call again → returns 159; `stored == 223`.
  - `test_short_embed_response_stores_nothing`: wrap `fake.embed` to drop the last vector of the response; `pytest.raises(ValueError)`; `stored == 0`.
  - `test_tagged_and_untagged_names_share_rows`: `embed_corpus(..., "fake") == 223`, then `embed_corpus(..., "fake:latest") == 0`.
  - `test_search_ranks_relevant_passage_first`: embed as `"fake"`; `q = session.get(Question, 2565).question`; `vec, _ = embed_query(fake, "fake", q)`; `hits = search(session, "fake", vec, 5)` → `len(hits) == 5`, `hits[0].passage_id == 26902850`, scores non-increasing.
  - `test_ties_ordered_by_passage_id`: add `Embedding(model="tie:latest", passage_id=p, embedding=[1.0, 0.0])` for the 3 largest fixture passage IDs, inserted in descending order; `search(session, "tie", [1.0, 0.0], 10)` → those 3 IDs ascending, each score `== pytest.approx(1.0)`.
  - `test_models_of_different_sizes_coexist`: `embed_corpus` with `FakeOllama(dim=256)` as `"fake-a"` and `FakeOllama(dim=64)` as `"fake-b"`; a 256-dim query searched under `fake-a` and a 64-dim query under `fake-b` both return k hits, no error, and every hit ID is a fixture passage.
  - `test_search_unknown_model_is_empty`: `search(session, "absent", [1.0, 0.0], 5) == []`.
  - `test_nomic_document_prefix_reaches_client`: `embed_corpus(session, fake, "nomic-embed-text")`; every input in every embed call starts with `"search_document: "`, every call's `model == "nomic-embed-text:latest"`.

- [ ] **Step 3: Run to verify they fail.** `cd backend && uv run pytest tests/unit/test_prefixes.py -v` and `uv run pytest tests/integration/test_embeddings.py -v` → FAIL (`ModuleNotFoundError: rag_eval.embeddings`).

- [ ] **Step 4: Implement `rag_eval/embeddings.py`** per spec §5.4:
  - `embed_corpus`: log the missing count; loop: select `Passage.id, Passage.text` where `NOT EXISTS` an `Embedding` for `(canonical model, Passage.id)`, `ORDER BY id LIMIT BATCH_SIZE`; empty → return; prefix each text; `llm.embed`; pair with `zip(rows, vectors, strict=True)` **before** any insert; `postgresql.insert(Embedding).on_conflict_do_nothing()`; `session.commit()`; log `"{model}: {done}/{total} embedded, ~{eta} left"` (ETA format is yours). Docstring: it commits per batch (unlike `data.load`), which is what makes it resumable; it never warms up.
  - `search`: `select(Embedding.passage_id, 1 - dist).where(Embedding.model == canonical(model)).order_by(dist, Embedding.passage_id).limit(k)` with `dist = Embedding.embedding.cosine_distance(vector)`; return `[Hit(*row) for row in ...]`.
  - Module logger `logging.getLogger(__name__)`. Import `rag_eval.db` only in Task 4's `__main__` block, not at module top.

- [ ] **Step 5: Run to verify they pass.** Both commands from Step 3 → PASS. Then `uv run pytest tests/unit` and `uv run pytest tests/integration` → all PASS (the integration session rolls back each test's commits: they are savepoint releases).

- [ ] **Step 6: Commit.**

```bash
git add backend/src/rag_eval/embeddings.py backend/tests/unit/test_prefixes.py backend/tests/integration/test_embeddings.py
git commit -m "feat(embeddings): resumable per-model corpus embedding and exact cosine search"
```

---

### Task 4: `task data:embed`, CLI, acceptance on real Ollama

**Files:**
- Modify: `backend/src/rag_eval/embeddings.py` (`if __name__ == "__main__":` CLI)
- Modify: `Taskfile.yml` (`data:embed`), `docs/roadmap.md` (B2 heading `features/ollama-client`)

**Interfaces:**
- Consumes: `embed_corpus`, `canonical`, `embed_query`, `search` (Task 3); `llm.connect` (Task 1); `rag_eval.db.engine` (B1).
- Produces: `python -m rag_eval.embeddings MODEL`; `task data:embed MODEL=…`.

- [ ] **Step 1: CLI.** argparse, one positional `model`; `logging.basicConfig(level=logging.INFO)`; `with Session(engine) as session:` call `embed_corpus(session, connect(), model)`; then print the number of rows stored for `canonical(model)`. No test: it is glue; Step 3 exercises it.

- [ ] **Step 2: Taskfile.** After `data:fixture`:

```yaml
  data:embed:
    desc: Embed the corpus with one embedding model, resumable (task data:embed MODEL=bge-m3)
    dir: backend
    requires:
      vars: [MODEL]
    cmds:
      - task: db:up
      - task: db:migrate
      - uv run python -m rag_eval.embeddings {{.MODEL}}
```

Roadmap: change `### B2 \`feat/ollama-client\`` to `### B2 \`features/ollama-client\``.

- [ ] **Step 3: Gates.** `task check` → ruff, pyright, Biome, tsc clean. `task test` → unit + integration PASS.

- [ ] **Step 4: Acceptance (manual, real Ollama, spec §7).** Needs `task data:import` done and `task doctor` green.
  - `task data:embed MODEL=nomic-embed-text` first (smaller, ~2 h on CPU) or `bge-m3` (~3 h): logs one line per batch. Ctrl-C after a few batches, rerun → resumes from the stored count. When done, `SELECT count(*) FROM embeddings WHERE model='bge-m3:latest'` = 40181. Rerun → embeds 0, exits in seconds.
  - Search by hand, one-off (not committed): for one `dev-20` question, `embed_query(connect(), "bge-m3", q)` then `search(session, "bge-m3", vec, 5)` → at least one ID in its `relevant_passage_ids`. Paste the snippet and output in the PR description.
  - `task db:reset && task db:migrate` works; `\dx` shows `vector` (then re-import if you need the data back).

- [ ] **Step 5: Commit.**

```bash
git add backend/src/rag_eval/embeddings.py Taskfile.yml docs/roadmap.md
git commit -m "feat(embeddings): task data:embed CLI"
```
