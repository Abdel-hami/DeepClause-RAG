# DeepClause — Contract Intelligence

Ask questions about contract excerpts and inspect the file, PDF page and chunk
behind each answer. FastAPI, Gradio and Qdrant remain the application architecture.

## Pipeline and ownership

```text
PDFs → page text → CSV metadata → section-aware overlapping chunks
     → normalized BGE dense vectors + BM25 sparse vectors → Qdrant

Question + optional explicit metadata filters
     → dense/sparse prefetch → RRF fusion → optional Cohere rerank
     → bounded, labeled evidence → one Groq generation call
     → Markdown answer + excerpt citations + timing/token measurements
```

| Component | Owner / authoritative files |
|---|---|
| PDF extraction, page numbering | `ingestion/loaders.py` |
| Contract metadata | `ingestion/metadata.py`, supplied CUAD CSV |
| Legal sections and overlapping chunks | `ingestion/chunking.py` |
| Embedding and vector persistence | `ingestion/vectorStore.py` |
| Explicit filters, hybrid search, optional reranking | `retrieval/` |
| Retrieval orchestration and stage timing | `pipeline.py` |
| Evidence budget, citation IDs, generation/retries | `generation/llm_client.py`, `generation/question_answering.py` |
| Request validation, authentication, JSON/SSE transport | `api/routers/query.py`, `fastapiMain.py` |
| Answer/evidence display and streaming client | `frontend/gradio_interface.py` |
| Frozen dataset, answer collection, judging and comparison | `evals/` |
| Dependency versions | `pyproject.toml` → `uv.lock` → generated `requirements.txt` |

## Run with Docker Compose

For a fresh checkout of the default `master` branch:

```powershell
git clone https://github.com/Abdel-hami/DeepClause-RAG.git
Set-Location DeepClause-RAG
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Set `OPENAI_API_KEY` for
evaluation; `COHERE_API_KEY` is optional. Never commit `.env`. `API_KEY`, when set,
protects both query endpoints; the Gradio server supplies it without exposing it
to the browser.

For an existing checkout, keep your `.env` and `qdrant_storage/`, update `master`,
and rebuild. Compare new settings with `.env.example` instead of overwriting your
configured environment file.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit .env locally, then:
docker compose up -d --build
docker compose ps
```

- [Gradio UI](http://localhost:7860)
- [API documentation](http://localhost:8000/docs)
- [Readiness](http://localhost:8000/health)
- [Qdrant dashboard](http://localhost:6333/dashboard)

Services bind to localhost. The API uses the Compose hostname `qdrant`; a Python
process running on the host must use `QDRANT_HOST=localhost`. Qdrant's existing
`./qdrant_storage` bind mount is preserved. The embedding/BM25 cache persists in a
named Docker volume. The first startup downloads model assets; later starts reuse
them. CPU inference is the default; CUDA packages and GPU-only providers are not
required. `/health` reports 503 until the configured collection exists.

Place the [CUAD dataset](https://www.atticusprojectai.org/cuad) PDFs and
`master_clauses.csv` under `data/` (data is not committed). To ingest a **new**
collection with the revised parser/chunker:

```powershell
docker compose run --rm -e QDRANT_COLLECTION=contracts_v2 api python ingestionPipeline.py --data-dir /app/data/full_contract_pdf --metadata-csv /app/data/master_clauses.csv
```

Then set `QDRANT_COLLECTION=contracts_v2` in `.env` and recreate the API with
`docker compose up -d api`. Existing vectors stay usable without re-ingestion.
Use a new collection when changing parsing/chunking: old content-derived IDs
cannot identify superseded chunks. Repeating identical ingestion in the same
new collection upserts stable IDs. Ingestion does not delete documents or migrate
an existing collection's BM25 schema. Newly created collections enable Qdrant IDF;
the legacy collection retains its original scoring configuration.

PDF pages are retained independently. `page` remains zero-based for compatibility;
`page_number` and displayed citations are one-based physical PDF pages, which may
differ from printed page labels. PDFs with no text require OCR; this application
reports that condition rather than silently treating them as searchable.

## API

`POST /query` returns the complete answer. `POST /query/stream` emits SSE events
`status`, `sources`, `token`, `done`, or `error`. The final event includes the same
answer, sources, timings, model and usage as the JSON endpoint. Streaming uses a
single generation call; it never reruns retrieval or restarts a partial answer.
Clients must treat an error or missing `done` event as an incomplete answer.

```json
{
  "query": "What notice is required for termination?",
  "top_k": 6,
  "filters": {"source_file": "Agreement.PDF"}
}
```

`top_k` defaults to 6 and accepts 1–12. Questions accept 1–2,000 characters.
Filters support exact `source_file`, `party_1`, `party_2`, `contract_type`, and
`governing_law` values. Quoted PDF filenames in the question also select those
documents; an explicit filter takes precedence. Filenames must match stored
metadata, including case. Party names, dates and legal concepts are never guessed
to create hard filters. Document selectors are removed only from embedding/rerank
inputs so long filenames do not dominate clause matching; the original question
is preserved for generation. Use a filename when asking about “this agreement.”

Sources expose stable `[S1]` identifiers, filenames, physical pages, extracted
section titles when available, chunk IDs and the full retrieved excerpt. Context
deduplication within each document and a 12,000-character budget retain complete excerpts rather than
cutting off qualifications. Legacy metadata-derived dates are not substituted for
contract evidence. Unknown citation IDs or a missing citation produce warnings;
this check does not prove that each legal assertion is entailed by its citation.

Empty retrieval returns an evidence-insufficient answer with zero LLM tokens.
Groq authentication failures are sanitized 503 responses. Long rate limits return
429 plus `Retry-After`; streaming failures communicate the status and retry delay in an SSE error.
Non-streaming generation retries one short rate limit (≤2 seconds) or transient
connection/5xx failure. SDK retries are disabled to avoid multiplying attempts. Output-limit truncation
is reported as an incomplete response and never automatically regenerated.
Cohere failures retain hybrid order; rejected credentials disable further Cohere
calls for the process, while transient failures pause reranking for 60 seconds.

## Groq model decision — verified 2026-12-14

Default: **`openai/gpt-oss-120b`**, low reasoning effort, reasoning excluded from
the answer, at most 1,536 completion tokens (including reasoning). Override with
`GROQ_MODEL`. This is a production model with sufficient context for legal evidence
and a larger model capacity than the 20B alternative; task-specific superiority
has not been established by a model comparison.

| Model | Published context | Published speed | Published free plan |
|---|---:|---:|---|
| GPT-OSS 120B | 131,072 tokens | ~500 tokens/s | 10 RPM, 100 RPD, 8K TPM, 200K TPD |
| GPT-OSS 20B | 131,072 tokens | ~1,000 tokens/s | same limits |
| Llama 3.3 70B | 131,072 tokens | ~280 tokens/s | enterprise access listed |

These speeds are provider figures, **not application benchmarks**. The original
Llama model returned `404 model_not_found` for the available account. The selected
120B model returned 200; its response headers reported 100 requests/day and 8,000
tokens/minute. Account limits can differ and change; consult the organization
console. No automatic model fallback spends another generation request.

Official references: [models](https://console.groq.com/docs/models),
[rate limits](https://console.groq.com/docs/rate-limits),
[GPT-OSS reasoning options](https://console.groq.com/docs/reasoning).

## Evaluation

The checked-in `evals/golden_dataset_ragas_ready.json` contains **24** questions,
references, historical answers and retrieved contexts. Keep it frozen when
comparing runs. The runner hashes the ordered question/reference pairs and rejects
comparisons with changed pairs. Collection retains failed rows instead of silently
dropping difficult examples. Generated runs are local under ignored `evals/results/`.
Add `--retry-failed` to a scoring command to retain successful saved metrics and
retry only missing/failed metrics, with cumulative judge token accounting.

```powershell
# Score stored baseline answers without calling Groq again.
docker compose exec api python -m evals.ragas --input evals/golden_dataset_ragas_ready.json --output evals/results/before-scored.json

# Collect current answers. Pace outside the measured query time for the free plan.
docker compose exec api python -m evals.build_golden_dataset --output evals/results/after.json --request-interval 30
docker compose exec api python -m evals.ragas --input evals/results/after.json --output evals/results/after-scored.json

# Refuses comparison if questions, references or ordering changed.
docker compose exec api python -m evals.ragas --compare evals/results/before-scored.json evals/results/after-scored.json
```

Evaluation uses RAGAS 0.4.3 collections and native `AsyncOpenAI` through
`OPENAI_API_KEY`, with **`gpt-4o-mini`** as judge (up to 4,096 output tokens for structured judgments) and `text-embedding-3-small` for
Answer Relevancy. Metrics: Faithfulness, Answer Relevancy, Context Precision,
Context Recall and Factual Correctness (F1). Reference-based metrics are skipped
when no reference exists. The five metrics run concurrently for one sample at a time. Each metric records its own error; missing scores are
not converted to zero or included in an average. Reports include sample counts,
pipeline failures and metric failures. The CLI exits nonzero on failures.

Application measurements are separate from evaluation cost:

- `search_seconds`: query embeddings and Qdrant fusion/filtering.
- `rerank_seconds`: reranking and evidence preparation.
- `retrieval_seconds`: both retrieval stages combined.
- `generation_seconds`: prompt construction and provider generation, including retries.
- `end_to_end_seconds`: pipeline retrieval through the completed answer; excludes
  startup, pacing, HTTP/browser transport and judge calls.
- `usage`: provider-reported application input/output/total tokens; reasoning is
  included in the provider output count. Missing usage is unknown, not zero.
- `judge_usage` and `evaluation_seconds`: actual OpenAI judge/embedding usage and
  scoring wall time, independent of application measurements.

Reported timing/token distributions include means, medians, p95 and counts.
The historical dataset has no original timing/token measurements. The original
live application could not generate a successful answer with the retired account
model, so a successful end-to-end latency improvement cannot be claimed.

**Dataset caveat:** the first reference says the On2 agreement's initial term is
one year, while its retrieved Section 9.1 states eighteen months. Keep this
disagreement visible: reference-based scores can penalize an evidence-grounded
answer. Do not edit references between the before/after runs to improve scores.
All judge scores remain statistical assessments, not legal verification.

Official references: [RAGAS 0.4 migration and collections](https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/),
[modern embedding providers](https://docs.ragas.io/en/stable/references/embeddings/).

## Local development and tests

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/) are supported.

```powershell
uv sync --frozen --extra eval
$env:QDRANT_HOST='localhost'
uv run uvicorn fastapiMain:app --host 127.0.0.1 --port 8000
# In another terminal:
uv run python main.py
# Regression tests (no external API requests):
docker compose run --rm --no-deps api python -m unittest discover -s tests -v
```

The container includes evaluation tools so the complete workflow can be tested in
the same image. For a minimal local runtime omit `--extra eval`. RAGAS still brings
some LangChain packages transitively; they are not direct application dependencies.
`requirements.txt` is a generated UTF-8 alternative for pip, not a second version
source. The original file used UTF-16; the export now uses a portable text encoding:

```powershell
uv lock
uv export --frozen --extra eval --no-dev --no-hashes --no-emit-project --emit-index-url -o requirements.txt
```

Release metadata was checked against the official PyPI registry on 2026-12-14.
Newer major versions exist (including Cohere 7, PyMuPDF 2 and sentence-transformers
6). These working libraries were not upgraded across major versions without a
pipeline-specific need. RAGAS 0.4.4 is available; 0.4.3 is deliberately retained
for the paired judge run, using its supported collections API. CPU PyTorch retains
the existing 2.6 model runtime, removing the CUDA distribution and unused
torchvision/torchaudio. Direct LangChain umbrella, community, Hugging Face,
Qdrant integration and parser-grammar dependencies were removed where the
application no longer consumes them. Some remain required by the evaluation extra.
The pins describe the validated environment; they do not assert that every package
is the latest release. Review future upgrades against the same frozen dataset.

## Audit and change record — 2026-12-14

Baseline revision: `cf64fad`. Audited implementation: `338cfd5`, originally
developed on `improve/deepclause-rag-audit` and merged into the default `master`
branch on 2026-12-15. The measurements below remain the 2026-12-14 audit results.

The architecture review found clear module boundaries worth retaining. The main
boundary defects were the pipeline raising HTTP exceptions, citation identity
being discarded before generation, inferred filters having authority over document
selection, and dependency manifests defining different applications. The changes
keep those owners and repair the contracts between them.

| Finding / justification | Affected files | Change and validation |
|---|---|---|
| Two preparatory Groq calls added latency and could alter legal intent or exclude the right contract | `pipeline.py`, `retrieval/filters.py`, removed retrieval module, `main.py`, evaluation builder, notebook, dependency manifests | Original question retained for generation; PDF selectors become explicit filters and are excluded from clause matching; no preparatory LLM call |
| Prompt had text without document/page/chunk identifiers; source grouping dropped page zero | `generation/`, `pipeline.py` | Stable per-excerpt citations and complete source identity; page-zero and same-file/multiple-page regressions |
| Prompt inferred absence from incomplete excerpts | `generation/question_answering.py` | Evidence-insufficient language, exact defined terms and citation instructions |
| Loader flattened newlines, defeating section splitting; preamble and short clauses could disappear | `ingestion/loaders.py`, `ingestion/chunking.py` | Direct PyMuPDF, preserved line structure, preamble retention, shared splitter and bounded overlap; PDF/short-clause regressions |
| Metadata loop scanned the entire CSV per page; parties were parsed incorrectly | `ingestion/metadata.py` | Precomputed filename lookup and metadata once per CSV row, robust party splitting, unknown dates retained |
| Forced CUDA and localhost broke ingestion in Docker; IDs merged identical text on different pages; all embeddings held in memory | `ingestion/vectorStore.py`, `ingestionPipeline.py` | CPU default, environment address, page/offset-aware IDs, batches of 32, working CLI and explicit source index |
| Fusion output had implicit default candidate count; BM25 treated queries as documents | `retrieval/hybridSearch.py` | Explicit 20-candidate fusion and correct `query_embed`; retain normalized BGE and existing vectors |
| Cohere was mandatory, with no failure policy | `retrieval/reranker.py` | Current v2 client, bounded timeout/no SDK retries, hybrid-order fallback and temporary cooldown |
| Original generation model unavailable; unbounded/default retry behavior hid failures | `generation/llm_client.py` | Configurable production GPT-OSS model, bounded output/retries, sanitized errors, no automatic fallback call |
| Missing documented health/stream routes, required unbounded top_k, core coupled to HTTP | `api/routers/query.py`, `fastapiMain.py`, `pipeline.py` | Validation defaults, readiness, JSON/SSE integration, optional API key; transport owns HTTP error mapping |
| UI rendered unescaped model/doc content as HTML and blocked until full completion | `frontend/gradio_interface.py`, `main.py` | Responsive Gradio layout, safe Markdown, escaped expandable evidence, progress/error/interrupted-stream handling |
| Legacy RAGAS metrics and Groq judge; failures skipped, no latency/token attribution | `evals/`, manifests | Supported collections, OpenAI judge, five metrics, frozen-pair hash, per-stage measurements and explicit failures |
| Docker/host dependencies differed and container omitted ingestion/eval/UI | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, manifests, `.env.example` | Locked CPU dependencies, pinned Python/uv image, persistent model cache, pinned Qdrant, complete application image |

The BGE model was retained to preserve the 1,024-dimensional collection. Its
optional query prefix was not introduced without a dedicated retrieval comparison;
the [model card](https://huggingface.co/BAAI/bge-large-en-v1.5) supports unprefixed
queries. [Qdrant's Query API](https://qdrant.tech/documentation/search/hybrid-queries/)
supports the retained RRF fusion. The reranker keeps `rerank-v3.5` while using the
[Cohere v2 request contract](https://docs.cohere.com/v2/reference/rerank).

### Baseline execution

- Existing Docker image: 11.3 GB reported by `docker images`.
- Fresh baseline `docker compose up -d --build`: attempted; interrupted after
  approximately 22 minutes while downloading the large base image. This is a
  network/cold-build observation, not a measured code performance defect.
- Existing image started via Compose; Qdrant loaded **33,602** existing points.
  Its OpenAPI exposed only `/query`; `/health` and streaming were absent.
- First startup attempted another 1.34 GB embedding download. Reusing the identical
  host-cached weights allowed startup; cache persistence is now explicit.
- Original live pipeline: eight attempts, zero successful answers. One database
  transport failure and seven generation failures; direct original-model probe
  returned `404 model_not_found`. Failed-request times cannot serve as a successful
  generation benchmark. Original preparation used two Groq calls per question.

### Measured comparison and final Docker validation

The initial optimized run used the original 33,602-point collection, unchanged questions
and references, `top_k=6`, BGE CPU inference (two OpenMP threads), Cohere v2 with
fallback enabled, and Groq GPT-OSS 120B. It completed **24/24** questions without
pipeline errors. Request pacing (30 seconds) is excluded from these measurements.
These are host Python 3.11 measurements; Docker integration is verified separately.

| Optimized stage | Mean | Median | p95 | Samples |
|---|---:|---:|---:|---:|
| Search (embedding + Qdrant) | 2.915 s | 1.828 s | 11.333 s | 24 |
| Reranking + evidence preparation | 1.636 s | 0.554 s | 10.211 s | 24 |
| Total retrieval | 4.551 s | 2.768 s | 12.825 s | 24 |
| Generation | 1.432 s | 1.265 s | 2.703 s | 24 |
| End-to-end pipeline | 5.984 s | 4.299 s | 15.309 s | 24 |

Mean provider-reported application usage was **1,835 input + 166.17 output =
2,001.17 total tokens/query** (24 samples; output includes reasoning). Retrieval is
still the dominant measured stage. A Cohere transport failure exercised the
hybrid-order fallback; network delays remain part of the measured distribution.
These results do not establish a latency improvement over the unavailable original
model, nor superiority over other Groq models.

A separate offline metadata benchmark used 256 synthetic page documents matched
against the same 510-row CUAD CSV, three repetitions on the same host. Mean metadata
enrichment time changed from **14.186 s to 0.395 s** (individual baseline trials:
14.066/13.726/14.766 s; updated: 0.331/0.420/0.434 s). This measures only CSV metadata
processing, not complete PDF ingestion or query latency.

The first complete quality comparison was not an overall improvement:

| RAGAS metric | Stored baseline | Initial optimized run | Count per run |
|---|---:|---:|---:|
| Faithfulness | 0.8586 | 0.8620 | 24 |
| Answer Relevancy | 0.5823 | 0.4706 | 24 |
| Context Precision | 0.5501 | 0.4567 | 24 |
| Context Recall | 0.5000 | 0.5000 | 24 |
| Factual Correctness F1 | 0.2900 | 0.2083 | 24 |

All five metrics were scored on the same 24 question/reference pairs with
`gpt-4o-mini` and RAGAS 0.4.3. One failed baseline Faithfulness judgment was retried
without rerunning successful metrics, with a larger structured-output allowance.
The historical answers' original generation configuration and timings are not
recorded, so this is a diagnostic comparison, not a controlled causal benchmark.
Some terse references also omit the question's subject, limiting reference-based
judgment reliability (for example, the correct September 7, 1999 answer received
zero factual-correctness credit).

Inspection of the initial run found document filenames dominating semantic search
and reranking, including irrelevant first-page hits. The next iteration separates
explicit document selection from clause matching, keeping the original question
for generation. The final run completed 24/24 questions with zero pipeline/metric errors:

| RAGAS metric | Stored baseline | Final run | Count per run |
|---|---:|---:|---:|
| Faithfulness | 0.8586 | 0.9250 | 24 |
| Answer Relevancy | 0.5823 | 0.5114 | 24 |
| Context Precision | 0.5501 | 0.5457 | 24 |
| Context Recall | 0.5000 | 0.5000 | 24 |
| Factual Correctness F1 | 0.2900 | 0.2358 | 24 |

Grounding improved. Relevancy and Factual Correctness remained below the
historical baseline; Context Precision and Recall were roughly unchanged. The
revised run improved every non-recall metric over the first optimization. All
samples and known reference disagreements are retained for review against the
actual contract text.

| Final stage | Mean | Median | p95 | Samples |
|---|---:|---:|---:|---:|
| Search | 0.934 s | 0.563 s | 3.089 s | 24 |
| Reranking + evidence preparation | 1.170 s | 0.673 s | 3.242 s | 24 |
| Retrieval total | 2.104 s | 1.383 s | 5.146 s | 24 |
| Generation | 2.005 s | 1.716 s | 3.791 s | 24 |
| End-to-end pipeline | 4.109 s | 3.471 s | 6.953 s | 24 |

Final mean application usage: **1,860.54 input + 222.50 output = 2,083.04 tokens**.
The observed difference from the first optimization includes network/cache
variability and a prompt correction; it is not an isolated speedup experiment. Docker validation overlapped part of collection
on the workstation; these are observations, not a controlled load test.
The baseline judge used 600,345 chat tokens and 1,912 embedding tokens including
its failed judgment/retry; final judging used 513,893 chat tokens and 1,873
embedding tokens. These are evaluation costs, separate from application usage.
The initial passes used a 1,024-token structured-output ceiling; the failed
baseline judgment and final pass used 4,096 to prevent long judgments truncating.

The committed [audit comparison](evals/results/audit_comparison.json) contains the
matching dataset hash, three run summaries, per-sample scores/timings/tokens,
versions, benchmark trials and validation evidence. Full answers/context artifacts
remain local in ignored result files; the original checked-in dataset is unchanged.

### Docker and browser validation

The source-mounted Docker preview passed real ingestion (13 pages → 100 chunks),
repeat-ingestion stability (100 points), filtered hybrid retrieval (20 hits), and
preservation of the original 33,602-point collection. It also passed readiness
(200), invalid input (422), and real SSE status/source/token/done events with usage
and citations. The preview image is distinguished from the locked final image in
the report; its unpinned libraries differ from the host environment.

Browser checks passed an actual streamed question, citation navigation/expansion,
empty-input feedback and a populated 390-pixel mobile viewport without horizontal
overflow. Same-text excerpts from different contracts retain separate citation identities. Visual testing caught and fixed an optional Gradio textbox supplying
`None`, and improved dark-mode text contrast. All 21 offline regression tests pass.

Final locked-image validation passed:

- Python 3.12.14, CPU PyTorch 2.6.0+cpu, RAGAS 0.4.3 and all pinned dependencies;
  `uv pip check` confirmed 138 compatible installed packages.
- All **21 regression tests passed inside Docker**. Hashes for 22 source/config
  files matched the workspace, and the image contained no `.env` file.
- Final Compose API and Qdrant were healthy; Gradio was running at port 7860.
  The pinned Qdrant tag resolved to the identical baseline database image.
- Fresh isolated ingestion: **13 pages → 100 chunks**, still **100 points** after
  repeating ingestion; filtered hybrid search returned 20 hits. The original
  collection remained at **33,602 points**. The test included model loading and
  two embedding/upsert passes (171.34 seconds); this is not an ingestion speedup
  comparison against the preview's different runtime.
- Real final-image SSE request: status/source/token/done events, six cited
  excerpts, token usage and stage timings, with no citation warnings. The first
  post-startup request took 17.54 seconds in the pipeline; a subsequent warm
  Compose UI query reported 3.63 seconds. These two checks are not a latency
  distribution and are separate from the 24-case host benchmark.
- All five RAGAS metrics ran successfully on one saved CUAD sample **inside the
  final container**, using the real OpenAI key, with no answer regeneration.
- Docker reported **3.86 GB** for the final application image versus **11.3 GB**
  for the baseline (`docker image ls`, same environment). Model caches are separate
  from image size. Cold downloads were network-limited; a final source rebuild
  reused the locked dependency layer and completed in about five seconds.

After starting the Compose services, open the application at
[localhost:7860](http://localhost:7860).

## Data and limits

CUAD contains commercial contracts and legal annotations and is licensed under
CC BY 4.0; consult its [dataset page](https://www.atticusprojectai.org/cuad).
Contract excerpts sent to Groq/Cohere/OpenAI follow those providers' terms. The
application does not implement OCR, conversation memory, multi-tenant isolation,
renewal alerts or production identity management. The local test notebook is
exploratory and is not a second pipeline implementation used by the application.
