# B2 `ollama-client` — Design

Date: 2026-12-13. Status: draft for approval.
Parent: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md` (v1 design), `docs/roadmap.md` (B2 entry),
`docs/superpowers/specs/2026-12-08-b1-data-model-import-design.md` (data tables, test harness).
Branch: `features/ollama-client`, merged into `develop`.

## 1. Intent

B2 gives the lab its only way to reach models and puts embeddings in Postgres. After B2:
- one thin module wraps the official `ollama` client: batched embeddings, chat with Ollama's timings, warm-up, and model listing;
- a deterministic fake stands in for that client in every automated test;
- the corpus can be embedded once per embedding model, resumably;
- an exact vector search returns ranked passages.

B3 (`answer()`) builds on the wrapper and the search. B4's "ensure embeddings" stage calls the same corpus-embedding
function that `task data:embed` calls.

## 2. Goals, non-goals, anti-goals

**Goals**
- `rag_eval/llm.py`: `embed`, `chat` (`think: false`, explicit `num_ctx` and temperature), `warm_up_embedding`,
  `warm_up_chat`, `list_models`, a `Timings` dataclass, and `connect()`.
- `rag_eval/embeddings.py`: per-model task prefixes, `embed_corpus` (resumable, idempotent), `embed_query`, exact `search`.
- `embeddings` table and `CREATE EXTENSION vector`, in a new Alembic revision.
- `tests/fake_ollama.py`: a deterministic, lexical fake of `ollama.Client`. No HTTP mocking library.
- `task data:embed MODEL=…`.

**Non-goals (later branches)**
- RAG prompts, `answer()`, the runs and run-results tables, and timing *storage* (B3).
- Jobs, the worker running stages, and progress on a job row (B4).
- Latency aggregates, tokens/s (B5). Judge JSON output, `format=` (B6). Model dropdowns in the API (B7).
- HNSW/ANN indexes, reranking.

**Anti-goals**
- A test that calls the real Ollama, or a unit test that needs the DB.
- An interrupted corpus embedding that has to start over, or a re-run that calls Ollama for passages already stored.
- Latency numbers silently distorted by the wrapper: missing `think: false`, an implicit `num_ctx`, a warm-up at a
  different `num_ctx` (forces a reload), or wrong units.
- Corpus and query embedded under different prefix conventions for the same model.

## 3. Constraints (checked on 2026-12-13, not from memory)

- **Python client `ollama` 0.6.5** (latest on PyPI):
  - `Client(host=None, *, timeout=None, ...)`. With no `host`, it reads `OLLAMA_HOST`, but this repo's `.env` has
    `OLLAMA_URL`, so `host` must be passed explicitly.
  - `embed(model, input, truncate=None, options=None, keep_alive=None, dimensions=None) -> EmbedResponse` (`embeddings`).
  - `chat(model, messages, *, tools, stream=False, think, logprobs, top_logprobs, format, options, keep_alive)`
    `-> ChatResponse` (`message.content`).
  - `list() -> ListResponse` (`models[].model`).
  - Timing fields on both responses, all optional ints in **nanoseconds**: `total_duration`, `load_duration`,
    `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`.
- **Ollama server 0.30.10**, measured on the host:
  - `/api/embed` returns `total_duration`, `load_duration` and `prompt_eval_count` only (no `prompt_eval_duration`, no `eval_*`).
  - It returns **unit-length vectors** (norm 1.0) for both bge-m3 (1024 dims) and nomic-embed-text (768 dims).
  - `embed(input=[])` and `chat(messages=[])` load a model without generating (`done_reason: "load"`).
  - A call with a different `num_ctx` than the loaded one **reloads the model** (2.07 s observed). A warm call still
    reports `load_duration` ≈ 150 ms, so only a large value means "cold".
  - Without `keep_alive`, a model unloads 5 minutes after its last call.
  - `think: false` is accepted by non-thinking models (`llama3.2`, `gemma3:4b`), so it can always be sent.
- **pgvector**: `pgvector` 0.5.1 (Python, `pgvector.sqlalchemy.Vector`); extension 0.8.7 in `pgvector/pgvector:pg17`.
  `POSTGRES_USER` is a superuser in that image, so the migration can create the extension in the dev, test and Compose DBs.
- **Corpus**: 40,181 passages, mean 1,484 characters. The longest is 33k characters; about 11 exceed bge-m3's loaded
  context of 4096 tokens. Ollama truncates them (server default `truncate: true`).
- **Throughput today**: both embedding models run **100% on the CPU** (`ollama ps`). That's a host ROCm issue, outside
  B2. bge-m3 measures about 0.28 s per passage at batch 16 or 64, so the full corpus takes **about 3 hours**.
- **Test harness** (B1):
  - `tests/integration/conftest.py` creates `rag_eval_test`, runs `alembic upgrade head`, then loads the fixture
    (10 questions, 223 passages).
  - Each test runs in an outer transaction with `join_transaction_mode="create_savepoint"`.
  - `test_migrations.py` runs `upgrade head`, `alembic check`, `downgrade base` (expects only `alembic_version`
    left), then `upgrade head` again.
  - `tests/` has no `__init__.py`. Unit and integration run as separate pytest invocations.

## 4. Approaches (decided in conversation)

1. **Vectors of different sizes.**
   - **Chosen: one `embeddings` table with an untyped `vector` column, filtered by model, exact search.** Adding an
     embedding model needs no schema change, so model names stay configuration. A search scans about 40k rows, which
     is fine at this size. Upgrade path (spec §6): a per-model HNSW expression index.
   - Rejected: a table per model (a migration or runtime DDL per model). A table per vector size (a migration per new
     size). Zero-padding to 1024 (a hack, and it breaks above 1024 dims).
2. **Distance.**
   - **Chosen: cosine (`<=>`); we never normalize.** Vectors are already unit length, so the ranking equals inner
     product, but cosine stays correct if a model or the fake returns vectors of another length.
   - Score = `1 - distance` (cosine similarity, higher is better). Ties are broken by `passage_id`.
3. **Task prefixes.**
   - **Chosen: a small `PREFIXES` table in `embeddings.py`, keyed by the model name without its tag.** It's applied by
     `embed_corpus` (document prefix) and `embed_query` (query prefix). The `llm.py` wrapper knows nothing about models.
   - Rejected: a prefix in `.env` or in the run config. It could mismatch embeddings already stored for a model. One
     model name must mean one embedding space.
4. **Resumable embedding.**
   - **Chosen: `embed_corpus` loops over "next 64 passages with no row for this model" and commits per batch.** The
     database is the checkpoint. A finished model costs one query and zero Ollama calls.
   - Progress is one `logging` line per batch. B4 adds a progress callback when it writes progress to the job row.
5. **Fake.**
   - **Chosen: lexical hashed bag-of-words** (words of ≥ 5 letters, `blake2b`, 256 slots, ±1 per word).
   - On the fixture it ranks a relevant passage 1st for 5/10 questions and in the top 5 for 9/10. So search really
     works in tests, and B5's metrics get non-trivial values.
   - Rejected: hash-random vectors (no way to show that search works).
6. **Injection.**
   - **Chosen: the client is a plain first parameter.** Only entry points call `connect()`.
   - The fake replaces the official `ollama.Client` (not our wrapper), so every line of the wrapper runs in tests.
   - Rejected: a module-level client created on import (hidden state, patched in tests). Faking our own wrapper
     (its mapping would only be checked by hand).
7. **Timings.**
   - **Chosen: one frozen `Timings` dataclass in milliseconds (float).** It includes wall-clock time and is returned
     by `embed` and `chat`.
   - Tokens/s is derived in B5, never stored.
8. **Warm-up.**
   - **Chosen: two load-only functions, `warm_up_embedding` and `warm_up_chat(num_ctx)`.**
   - `KEEP_ALIVE = "30m"` is a constant sent on every call.
   - Rejected: one `warm_up` that branches on whether `num_ctx` was given. `keep_alive` in `.env` (a value nobody
     tunes). Server-wide `OLLAMA_KEEP_ALIVE` (outside the repo, not reproducible).
9. **Chat surface.**
   - **Chosen: `messages`, with `num_ctx` and `temperature` required.** `think=False`, `stream=False` and
     `keep_alive` are always sent.
   - `format`, `seed`, `num_predict`, `done_reason` and streaming wait for a caller (B3/B6).

## 5. Decided design

### 5.1 Layout (new/changed)

```
backend/
  pyproject.toml                              # + ollama, pgvector (runtime); pytest pythonpath, pyright extraPaths
  migrations/versions/<rev>_embeddings.py     # CREATE EXTENSION vector + embeddings table
  src/rag_eval/
    models.py                                 # + Embedding
    llm.py                                    # wrapper over ollama.Client
    embeddings.py                             # prefixes, embed_corpus, embed_query, search; CLI
  tests/
    fake_ollama.py                            # FakeOllama, fake_vector
    unit/test_llm.py  unit/test_prefixes.py
    integration/test_embeddings.py
Taskfile.yml                                  # + data:embed
```

### 5.2 Table and migration

| Table | Columns |
|---|---|
| `embeddings` | `model text not null`, `passage_id bigint not null FK → passages`, `embedding vector not null` (untyped: no dimension); PK `(model, passage_id)` |

- **Model** (`models.py`): `Embedding`, with `embedding: Mapped[list[float]] = mapped_column(Vector())`
  (`pgvector.sqlalchemy.Vector`, no dimension).
- **Revision** (`down_revision = "d29ee56f69a0"`):
  - `upgrade`: `op.execute("CREATE EXTENSION IF NOT EXISTS vector")`, then `create_table`. The file imports
    `pgvector.sqlalchemy` for the column type.
  - `downgrade`: `drop_table`, then `op.execute("DROP EXTENSION IF EXISTS vector")`.
- **Compatibility**: `test_migrations.py` must pass unchanged. That covers `alembic check` (the model matches the
  migration; extensions aren't compared) and `downgrade base` leaving only `alembic_version`.
- **No index besides the PK.** The PK `(model, passage_id)` serves both the "missing for this model" anti-join and the
  `WHERE model = …` filter.
- **Size**: about 170 MB for bge-m3 and 125 MB for nomic-embed-text.

### 5.3 `rag_eval/llm.py`

```python
KEEP_ALIVE = "30m"   # sent on every call; every call resets the timer

class Client(Protocol):            # what we use of ollama.Client; satisfied by ollama.Client and FakeOllama
    def embed(...) -> ollama.EmbedResponse: ...
    def chat(...) -> ollama.ChatResponse: ...
    def list(self) -> ollama.ListResponse: ...

@dataclass(frozen=True)
class Timings:
    wall_ms: float                  # time.perf_counter() around the client call
    total_ms: float | None          # total_duration / 1e6
    load_ms: float | None           # load_duration / 1e6
    prompt_eval_ms: float | None    # prompt_eval_duration / 1e6 (chat only)
    prompt_eval_count: int | None
    eval_ms: float | None           # eval_duration / 1e6 (chat only)
    eval_count: int | None

def connect() -> ollama.Client:     # ollama.Client(host=os.environ["OLLAMA_URL"], timeout=300)
def embed(client, model, texts: list[str]) -> tuple[list[list[float]], Timings]
def chat(client, model, messages: list[dict[str, str]], *, num_ctx: int, temperature: float) -> tuple[str, Timings]
def warm_up_embedding(client, model) -> None
def warm_up_chat(client, model, num_ctx: int) -> None
def list_models(client) -> list[str]
```

- **`embed`** calls `client.embed(model=model, input=texts, keep_alive=KEEP_ALIVE)` and returns the vectors as lists
  of floats. It leaves `truncate` to the server default (true). It never sends `num_ctx`, so embedding calls and
  embedding warm-up both use Ollama's default context for the model.
- **`chat`** calls `client.chat(model=model, messages=messages, think=False, stream=False,
  options={"num_ctx": num_ctx, "temperature": temperature}, keep_alive=KEEP_ALIVE)` and returns `message.content`
  (`""` if empty).
- **Warm-up:**
  - `warm_up_embedding`: `client.embed(model=model, input=[], keep_alive=KEEP_ALIVE)`.
  - `warm_up_chat`: `client.chat(model=model, messages=[], options={"num_ctx": num_ctx}, keep_alive=KEEP_ALIVE)`.
    The caller must pass the same `num_ctx` as the timed calls that follow.
- **`list_models`**: `[m.model for m in client.list().models]`.
- **Errors**: `ollama.ResponseError` and `httpx` timeouts propagate. There are no retries.
- **Timeout 300 s**: the client's default is no timeout, so a hung Ollama would freeze the worker. 300 s covers a cold
  load plus one slow CPU batch.
- **Note for B3**: Ollama silently cuts a prompt longer than `num_ctx`. `Timings.prompt_eval_count` is the way to
  detect it.

### 5.4 `rag_eval/embeddings.py`

```python
BATCH_SIZE = 64
# Text an embedding model expects before each input: (query, document). Check the model card when adding a model.
# Changing an entry makes that model's stored embeddings stale: delete them and embed again.
PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}

class Hit(NamedTuple):
    passage_id: int
    score: float                    # cosine similarity, 1 - (embedding <=> query)

def canonical(model: str) -> str                      # "bge-m3" -> "bge-m3:latest"; tagged names unchanged
def embed_corpus(session, client, model) -> int       # passages embedded by this call
def embed_query(client, model, text) -> tuple[list[float], Timings]
def search(session, model, vector, k) -> list[Hit]
```

- **Model names**: every public function applies `canonical(model)` first. The stored key is then always tagged, so
  `bge-m3` and `bge-m3:latest` don't become two 3-hour embeddings of the same model. `PREFIXES` is looked up by the
  name without its tag.
- **`embed_corpus`**:
  1. Logs the number of passages that have no row for the model.
  2. Loops:
     - select `id, text` of the next `BATCH_SIZE` passages `WHERE NOT EXISTS` an embedding for `(model, id)`,
       `ORDER BY id`;
     - add the document prefix and call `llm.embed`;
     - pair the rows with the vectors using `zip(..., strict=True)`;
     - insert with `ON CONFLICT DO NOTHING` and `session.commit()`;
     - log `"{model}: {done}/{total} embedded, ~{eta} left"`.
  3. Stops when the select is empty and returns the count.
  - **It commits** (unlike B1's `load`, where the caller owns the transaction): per-batch commits are what make it
    resumable. The docstring says so.
  - The function never calls warm-up. Corpus embedding isn't timed.
- **`embed_query`**: adds the query prefix and calls `llm.embed` with one text. It returns the vector and the Timings,
  so B3 records the query-embedding time.
- **`search`**:
  `SELECT passage_id, 1 - (embedding <=> :q) FROM embeddings WHERE model = :m ORDER BY embedding <=> :q, passage_id LIMIT :k`
  (written with SQLAlchemy and `Embedding.embedding.cosine_distance(vector)`, so pgvector binds the parameter).
  - Exact, with no ANN index.
  - Search doesn't time itself: B3 times retrieval around this call.
  - It doesn't check that the model is fully embedded. B4's "ensure embeddings" stage guarantees that before
    retrieval.
- **CLI** `python -m rag_eval.embeddings MODEL`:
  - sets up `logging.basicConfig(level=INFO)`, opens `Session(engine)`, calls `embed_corpus(session, connect(), MODEL)`;
  - prints the total embeddings stored for the model.
  - Ctrl-C loses at most the current batch.
- **Known ceilings (written here, not handled in code):**
  - Two processes embedding the same model at once both do the work. `ON CONFLICT` keeps the data correct, but
    compute time is wasted.
  - Pulling a new version of the same Ollama tag mixes old and new vectors under one name. The rule: re-embed after
    such a pull.
  - If exact search gets slow (B3 measures retrieval ms), first try
    `ALTER TABLE embeddings ALTER COLUMN embedding SET STORAGE PLAIN`. It avoids TOAST lookups on 4 KB vectors.
    Then consider HNSW.

### 5.5 `tests/fake_ollama.py`

```python
def fake_vector(text: str, dim: int) -> list[float]
class FakeOllama:
    def __init__(self, dim: int = 256, reply: str = "fake answer", models: list[str] = [...]): ...
    calls: list[tuple[str, dict]]      # (method, kwargs) of every call, in order
    def embed(self, model, input, ..., keep_alive=None, ...) -> EmbedResponse
    def chat(self, model, messages, *, ..., think=None, options=None, keep_alive=None, ...) -> ChatResponse
    def list(self) -> ListResponse
```

- **`fake_vector`**:
  1. `re.findall(r"\w+", text.lower())`, keeping words of ≥ 5 letters.
  2. For each word: `h = int.from_bytes(blake2b(word, digest_size=8))`; add ±1 (sign from bit 32 of `h`) to slot
     `h % dim`.
  3. If no word is left, set slot 0 to 1.0 (never a zero vector, so the cosine is defined).
  - It doesn't normalize; cosine doesn't need it.
  - It uses `blake2b` and never `hash()`, which is salted per process.
- **`embed`**: one `fake_vector` per input, so `input=[]` returns `[]`. Durations are deterministic, for example
  1 ms per word. `prompt_eval_count` = word count.
- **`chat`**:
  - With `messages=[]` (a load), it returns empty content and `done_reason="load"`.
  - Otherwise it returns `reply`, with `eval_count` = words in `reply` and `prompt_eval_count` = words in all
    messages, plus deterministic durations.
- **`list`**: the `models` given to the constructor.
- **Calls**: every method appends its name and kwargs to `calls`.
- **What it doesn't have**: failure injection. Tests wrap a method when they need a failure.
- **Wiring:**
  - pytest `pythonpath = ["tests"]` and pyright `extraPaths = ["tests"]`, so both tiers can `from fake_ollama import FakeOllama`.
  - pyright checks that `FakeOllama` satisfies `llm.Client`. If pyright rejects `ollama.Client`'s overloaded `chat`
    against the Protocol, see §8.

### 5.6 Taskfile and dependencies

| Task | Does |
|---|---|
| `data:embed MODEL=…` | `requires: vars: [MODEL]`, then `db:up`, `db:migrate`, `uv run python -m rag_eval.embeddings {{.MODEL}}` (dir `backend`) |

- `ollama` and `pgvector` go in `[project].dependencies`, so they also land in the Docker image (`uv sync --no-dev`).
  `uv.lock` is updated.
- No new `.env` keys: `OLLAMA_URL` already exists. `keep_alive` and the timeout are constants.

## 6. Test plan

**Unit** (`tests/unit`, no DB, no Ollama, `FakeOllama`):
- `test_llm.py`:
  - `chat` sends `think=False`, `stream=False`, `options={"num_ctx": …, "temperature": …}` and `keep_alive="30m"`, and
    returns the reply.
  - Timings are converted from ns to ms. Missing fields come back as `None` (embed has no `eval_*`). `wall_ms >= 0`.
  - `embed` returns one vector per text, in order.
  - `warm_up_chat` sends `messages=[]` with the given `num_ctx`. `warm_up_embedding` sends `input=[]`.
    Both send `keep_alive`.
  - `list_models` returns the fake's names.
  - `connect()` uses `OLLAMA_URL` (checked through the client's base URL, without a request).
- `test_prefixes.py` (named apart from the integration `test_embeddings.py`: neither tier has an `__init__.py`, so
  two files with the same name would clash if both tiers ever ran in one pytest call):
  - `canonical` adds `:latest` only when there's no tag.
  - nomic-embed-text gets its query and document prefixes with or without a tag. bge-m3 and an unknown model get none.
  - `embed_query` sends the prefixed text.
  - `fake_vector` is deterministic across calls, ignores words shorter than 5 letters, and is never all zeros.

**Integration** (`tests/integration`, `rag_eval_test` + fixture, `FakeOllama`):
- `test_embeddings.py`:
  - `embed_corpus` on the fixture embeds all 223 passages in 4 batches. A second call returns 0 and makes no `embed`
    call.
  - **Resume**: wrap `fake.embed` so it raises on the 2nd batch. The first call raises with 64 rows stored. A second
    call adds the remaining 159.
  - **Search**:
    - for question 2565 ("Does armodafinil improve fatigue of glioma patients?"), its relevant passage is rank 1;
    - results are in descending score order and have length `k`;
    - ties come back in `passage_id` order.
  - **Two models of different sizes coexist**: embed with `FakeOllama(dim=256)` as `fake-a` and `FakeOllama(dim=64)`
    as `fake-b`. Search under each model returns only its own rows (no dimension error).
  - The nomic prefix reaches the client for documents (`model="nomic-embed-text"` with the fake).
- `test_migrations.py`: unchanged, and it must still pass with the new revision.

**Manual** (real Ollama, by hand, not in CI): the acceptance check below.

## 7. Acceptance

- `task test` (unit + integration) and `task check` green. No test reaches the real Ollama.
- `task data:embed MODEL=bge-m3` embeds the full corpus. `SELECT count(*) FROM embeddings WHERE model='bge-m3:latest'`
  = 40,181. Interrupting it with Ctrl-C and running it again resumes. Running it once more embeds 0 and exits quickly.
- A search by hand (a short Python snippet in the spec's PR, or `task db:shell` after `embed_query`) for a known
  `dev-20` question returns one of its relevant passages in the top 5.
- `task db:reset && task db:migrate` works, and `\dx` shows `vector`.

## 8. Calls made (correct if wrong)

- **Module names** `llm.py` and `embeddings.py`. Nothing is named `ollama.py`, which would shadow the package.
- **`canonical()`** adds `:latest` to untagged model names before storing or searching, as `scripts/doctor.sh` does.
- **Fake fixture question**: 2565 is the pinned search case. It has the clearest rank-1 margin (cosine 0.64) at
  256 dims. If the fake's recipe changes, the pinned question may change with it.
- **Typing fallback**: if pyright rejects `ollama.Client` against the `Client` Protocol (the overloads on `chat`),
  type the parameter as `ollama.Client` and make `FakeOllama` a subclass that never calls `super().__init__`. Any method
  left unfaked then fails instead of reaching the real Ollama.
- **Embedding calls never send `num_ctx`.** Truncation of the ~11 longest passages then follows Ollama's default
  context for the model. That's acceptable at this scale, and nothing to pin now.
- **`alembic check` on the untyped `Vector()`**: expected to pass (pgvector registers the type for reflection). If it reports a
  false type diff, fix it in `migrations/env.py` (e.g. a `compare_type` hook that ignores `vector`), not by typing the column.
- **The ROCm/CPU issue is flagged, not fixed.** The 3-hour estimate assumes the CPU. If the GPU starts working, embedding
  is much faster; nothing in B2 depends on it.

## 9. Left to the builder

- Exact log, print and error formats, and the ETA formula.
- The fake's exact duration numbers and default `models` list.
- Whether the search snippet for the acceptance check is a test helper or a one-off.
- Whether `Hit` is a `NamedTuple` or a dataclass.
