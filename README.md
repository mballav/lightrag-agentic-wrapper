# lightrag-agentic-wrapper

Agentic wrapper around [LightRAG](https://github.com/HKUDS/LightRAG). One Python API indexes documents and answers questions through either the embedded LightRAG SDK or a standalone LightRAG server. The HTTP API rewrites multi-turn questions, decomposes a question into a plan, and streams each result as it finishes.

The package installs two commands:

| Command | Purpose |
|---|---|
| `lightrag-wrapper` | Serve the HTTP API |
| `lightrag-wrapper-eval` | Compare native LightRAG with the agentic pipeline on a QA dataset |

## Features

- Embedded SDK and standalone LightRAG server, selected by `LIGHTRAG_MODE`
- Text and file ingest, track-id status, and LightRAG query modes (`local`, `global`, `hybrid`, `naive`, `mix`)
- LLM calls through [LiteLLM](https://docs.litellm.ai/), with one retry policy for every operation
- OpenAI and Gemini profiles. The Gemini profile uses the LightRAG server
- Streaming query API (`application/x-ndjson`)
- Evaluation harness for DRAGONBall, HotpotQA, MuSiQue, MoreHopQA, and FanOutQA

## Requirements

- Python 3.10 or newer
- API keys for the LLM and embedding provider you select
- Postgres, Milvus, and Neo4j for the default storage backends
- A running LightRAG server when `LIGHTRAG_MODE=server` (required for the Gemini profile)
- Docling when ingesting PDFs and other laid-out documents

## Installation

```bash
pip install lightrag-agentic-wrapper
```

From a checkout, including the test tools:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Quickstart

Copy the env templates, fill in secrets, and start the storage services (see [Docker](#docker)). Then:

```python
import asyncio
from lightrag_wrapper import LightRAGConfig, create_adapter

async def main():
    config = await LightRAGConfig.from_env()
    async with create_adapter(config) as rag:
        ingested = await rag.ingest_files(["notes.txt", "guide.md"])
        print(ingested.track_ids)
        status = await rag.ingest_status(ingested.track_ids)
        print(status)
        result = await rag.query("What is this about?", mode="mix")
        print(result.response)

asyncio.run(main())
```

`LightRAGConfig.from_env()` reads the split env files described below. Process environment variables override file values.

Chat, embeddings, and other model calls go through `LLMService`, which uses the same `LLM_*` and `EMBEDDING_*` variables as LightRAG. In embedded mode this service is the SDK's `llm_model_func` and `embedding_func`. In server mode the standalone LightRAG process makes its own model calls.

```python
from lightrag_wrapper import LLMService, LightRAGConfig

config = await LightRAGConfig.from_env()
llm = LLMService(config)
reply = await llm.complete(prompt="Summarize LightRAG in one sentence.")
vectors = await llm.embed(["doc one", "doc two"])
ranked = await llm.invoke("rerank", query="q", documents=["a", "b"])
```

Retries use tenacity (exponential backoff by default). LiteLLM's own retries are turned off so a call is retried once.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_NUM_RETRIES` | `3` | Attempts per call |
| `LLM_RETRY_STRATEGY` | `exponential_backoff_retry` | Or `constant_retry` |
| `LLM_RETRY_MIN_WAIT` | `1` | Minimum backoff, in seconds |
| `LLM_RETRY_MAX_WAIT` | `10` | Maximum backoff, in seconds |
| `LLM_DROP_PARAMS` | `true` | Drop unsupported OpenAI parameters |

## HTTP API

```bash
lightrag-wrapper
# equivalent: python -m lightrag_wrapper
```

The server listens on `APP_HOST` and `APP_PORT` (dev default `127.0.0.1:8000`). Interactive docs are at `http://127.0.0.1:8000/docs`.

| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/health` | — | Process status, mode, and storage backends |
| `POST` | `/ingest` | JSON `text` or `texts`, optional `source` / `sources`, optional `wait` | `IngestResult` |
| `POST` | `/ingest/file` | Multipart `files` (repeat the field for several files), optional `wait` | `IngestResult` |
| `POST` | `/ingest/status` | JSON `track_ids` | Per-track status |
| `POST` | `/query` | JSON `query`, optional `conversation_history` | NDJSON stream |

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"LightRAG is a graph-based RAG framework.\",\"source\":\"notes.txt\"}"

curl -X POST http://127.0.0.1:8000/ingest/file \
  -F "files=@notes.txt" -F "files=@guide.md"

curl -X POST http://127.0.0.1:8000/ingest/status \
  -H "Content-Type: application/json" \
  -d "{\"track_ids\":[\"upload_20250729_170612_abc123\"]}"

curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"What is LightRAG?\"}"
```

Uploaded files are staged in `WRAPPER_UPLOAD_DIR`, then ingested. That directory is separate from LightRAG's `INPUT_DIR`.

### Query stream

`POST /query` returns `application/x-ndjson`. With `conversation_history`, the question is rewritten first. The decomposer then builds a plan.

Each finished result node is one line, `{"id", "response", "references"}`, written as soon as that node finishes. `retrieve` nodes call LightRAG for context. The executor may search again a limited number of times when the evaluation asks for a different query. A result retrieve writes the answer for that line. A retrieve that feeds later nodes is kept and is omitted from the stream. `filter`, `transform`, `aggregate`, `compare`, `assemble`, `evaluate`, and `synthesize` are one LLM step over the parent outputs.

The mode router runs on the first search of each retrieve node. A follow-up search uses the mode from the evaluation. Routable modes are `local`, `global`, `hybrid`, `naive`, and `mix`. If decomposition produces no plan, the stream is one line for a context-only retrieval of the original question, with `"id": null`. A failure after streaming has started is a final `{"error": "..."}` line. A failure before the first line is an HTTP error.

## Configuration

Settings are split by owner. `APP_ENV=dev` (default) or `APP_ENV=prod` selects the set. `LLM_PROFILE=openai` or `gemini` selects the LLM overlay. `LightRAGConfig.from_env()` loads the base files with first-value-wins, then the selected profile replaces the LLM settings.

| File | What it owns |
|---|---|
| `env/stack/dev/` or `env/stack/prod/` | One credential file per data service. The wrapper and LightRAG server load `postgres.env`, `neo4j.env`, and `milvus.env`. `minio.env` is for the Milvus and MinIO containers. |
| `env/lightrag-config/.env.{APP_ENV}` | Embedding, storage backends, host endpoints, parser, indexing, LightRAG server |
| `env/lightrag-config/.env.{APP_ENV}.{LLM_PROFILE}` | LLM binding, model, host, and key for that family |
| `env/wrapper/.env.{APP_ENV}` | Adapter mode, wrapper HTTP, ingest and query defaults, host paths, `LLM_PROFILE` |
| `env/wrapper/.env.{APP_ENV}.{LLM_PROFILE}` | Wrapper LLM models for that family. The Gemini file sets `LIGHTRAG_MODE=server` |

Templates live in `env.example/`. Copy them to `env/` (gitignored) and fill in secrets:

```bash
# macOS / Linux
cp -R env.example env

# Windows
Copy-Item -Recurse env.example env
```

```
env.example/
  stack/dev/     postgres.env  neo4j.env  milvus.env  minio.env
  stack/prod/    postgres.env  neo4j.env  milvus.env  minio.env
  lightrag-config/.env.dev
  lightrag-config/.env.dev.openai
  lightrag-config/.env.dev.gemini
  lightrag-config/.env.prod
  lightrag-config/.env.prod.openai
  lightrag-config/.env.prod.gemini
  wrapper/.env.dev
  wrapper/.env.dev.openai
  wrapper/.env.dev.gemini
  wrapper/.env.prod
  wrapper/.env.prod.openai
  wrapper/.env.prod.gemini
```

Compose interpolation (`${APP_PORT}`, `${LLM_PROFILE}`, and the other `${...}` substitutions) reads a project `.env` or the shell. The split env files are loaded by each service through its `env_file` list. On the `app` and production `lightrag` services, `environment` replaces hostnames and paths that differ inside the Docker network (`postgres`, `neo4j://neo4j:7687`, `http://milvus:19530`, `http://docling:5001`, `/app/data/...`). Recreate the `lightrag` container after changing `LLM_PROFILE` so the server loads the other family.

Optional path overrides: `STACK_ENV_FILE`, `LIGHTRAG_ENV_FILE`, `WRAPPER_ENV_FILE`.

| Role | Variable | Default |
|---|---|---|
| KV store | `LIGHTRAG_KV_STORAGE` | `PGKVStorage` (Postgres) |
| Document status | `LIGHTRAG_DOC_STATUS_STORAGE` | `PGDocStatusStorage` (Postgres) |
| Vector store | `LIGHTRAG_VECTOR_STORAGE` | `MilvusVectorDBStorage` |
| Graph store | `LIGHTRAG_GRAPH_STORAGE` | `Neo4JStorage` (Bloom enabled) |
| Document parser | `LIGHTRAG_PARSER` | `*:docling;*:legacy` |
| Docling service | `DOCLING_ENDPOINT` | `http://127.0.0.1:5001` (Compose: `http://docling:5001`) |
| Multipart staging | `WRAPPER_UPLOAD_DIR` | `./data/wrapper/uploads` |

LightRAG still uses `WORKING_DIR` and `INPUT_DIR` for pipeline scratch files. Document graph, KV, and vector data live in Postgres, Milvus, and Neo4j. Embedded and server stores stay separate on disk.

Switch the backend in the wrapper env file:

```env
LIGHTRAG_MODE=embedded
# or
LIGHTRAG_MODE=server
LIGHTRAG_SERVER_URL=http://127.0.0.1:9621
```

## Docker

**Development** (`docker compose up`) starts Docling, Postgres, Neo4j (Bloom), Milvus, and the LightRAG server. The wrapper service in this file is commented out. Run the API on the host so it uses `localhost` from `env/lightrag-config` and the passwords from `env/stack/dev`.

```bash
cp -R env.example env   # Windows: Copy-Item -Recurse env.example env
docker compose up -d postgres neo4j milvus milvus-etcd milvus-minio docling
# Add the LightRAG server when LIGHTRAG_MODE=server:
docker compose up -d lightrag
lightrag-wrapper
```

**Production** (`docker compose -f docker-compose.prod.yaml up --build`) starts the wrapper container and the official LightRAG server against `env/stack/prod` and `env/wrapper/.env.prod` (`LIGHTRAG_MODE=server`). Run this file by itself. Combining it with `docker-compose.yaml` merges ports, volumes, and env files.

```bash
docker compose -f docker-compose.prod.yaml up --build
```

Point leftover scratch directories at a host disk with a project `.env` (Compose interpolation):

```env
LIGHTRAG_RAG_STORAGE=/var/lib/lightrag/rag_storage
LIGHTRAG_INPUTS=/var/lib/lightrag/inputs
WRAPPER_UPLOADS=/var/lib/wrapper/uploads
```

| Service | URL |
|---|---|
| Wrapper API | http://127.0.0.1:8000 |
| LightRAG server and WebUI | http://127.0.0.1:9621 |
| Neo4j Bloom | http://127.0.0.1:7474/bloom/ (bolt `neo4j://127.0.0.1:7687`, user from `env/stack/dev/neo4j.env`) |
| Postgres | `127.0.0.1:5432` (user and database from `env/stack/dev/postgres.env`) |
| Milvus | http://127.0.0.1:19530 (credentials from `env/stack/dev/milvus.env`) |

Neo4j uses the Enterprise image with Bloom and a 30-day evaluation agreement (`NEO4J_ACCEPT_LICENSE_AGREEMENT=eval`). Place a Bloom license in `./licenses` (mounted at `/licenses`) when you have one.

If the LLM or embedding endpoint runs on the host (for example Ollama), set `LLM_BINDING_HOST` and `EMBEDDING_BINDING_HOST` to `host.docker.internal` for containers.

## Evaluation

The evaluation command indexes the passages for a sample of questions, then answers each question twice: once with native LightRAG, and once with the agentic pipeline (rewrite, decompose, execute). An LLM judge scores the pair in both presentation orders on Comprehensiveness, Diversity, Empowerment, and Overall. Passages are ingested once. `--repeat` runs the comparison again on that same index.

```bash
lightrag-wrapper-eval --help
# equivalent: python -m lightrag_wrapper.evaluation --help
```

### Before you run

1. Copy `env.example/` to `env/` and set LLM and embedding keys.
2. Start Postgres, Neo4j, and Milvus (`docker compose up -d postgres neo4j milvus milvus-etcd milvus-minio`).
3. For `--model-profile gemini`, or any config with `LIGHTRAG_MODE=server`, start the LightRAG server with that same profile and recreate it when the profile changes. OpenAI runs embedded.
4. Place dataset files where `--data` can read them. DRAGONBall is the one set the command can download.

The run uses an isolated working directory (`./data/eval/rag_storage`) and workspace (`evaluation`), so it stays off the application index. DAG images are turned off for the run.

### Run

DRAGONBall, 15 questions, downloaded on first use into `./data/eval/datasets/dragonball_en.json`:

```bash
lightrag-wrapper-eval --dataset dragonball --limit 15 --model-profile openai
```

A local HotpotQA file, 100 questions, two repeats:

```bash
lightrag-wrapper-eval \
  --dataset hotpotqa \
  --data ./data/eval/datasets/hotpot_dev_distractor_v1.json \
  --limit 100 \
  --repeat 2 \
  --seed 0 \
  --concurrency 2 \
  --native-mode mix \
  --model-profile openai
```

Index the passages and skip answering:

```bash
lightrag-wrapper-eval \
  --dataset musique \
  --data ./data/eval/datasets/musique.jsonl \
  --limit 100 \
  --ingest-only
```

One or more question ids. This selection ignores `--limit`, `--seed`, and `--category`. Unknown ids are skipped.

```bash
lightrag-wrapper-eval \
  --dataset hotpotqa \
  --data ./data/eval/datasets/hotpot_dev_distractor_v1.json \
  --question-id 5a8b57f25542995d1e6f1371,5a7a06935542990198eaf050
```

On Windows PowerShell, continue a command with a backtick instead of `\`.

Every flag has an `EVAL_*` environment variable of the same name (`EVAL_DATASET`, `EVAL_DATA`, `EVAL_LIMIT`, `EVAL_SEED`, `EVAL_REPEAT`, `EVAL_CATEGORY`, `EVAL_QUESTION_ID`, `EVAL_CONCURRENCY`, `EVAL_NATIVE_MODE`, `EVAL_JUDGE_MODEL`, `EVAL_PRICES`, `EVAL_OUTPUT_DIR`, `EVAL_WORKING_DIR`, `EVAL_WORKSPACE`, `EVAL_DISABLE_RERANK`, `EVAL_INGEST_ONLY`). A flag on the command line wins.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `dragonball` | `dragonball`, `fanoutqa`, `hotpotqa`, `morehopqa`, or `musique` |
| `--data` | — | Path to the dataset file. Required except for DRAGONBall |
| `--limit` | `15` | Questions to sample after the category filter |
| `--seed` | `0` | Sample seed. The same seed and file return the same ids |
| `--repeat` | `1` | Comparisons per question after the single ingest |
| `--category` | — | Keep one category, domain, or reasoning type |
| `--question-id` | — | Comma-separated ids |
| `--concurrency` | `2` | Questions in flight inside one repeat |
| `--native-mode` | `mix` | Retrieval mode for the native LightRAG answer |
| `--model-profile` | env `LLM_PROFILE` | `openai` (embedded) or `gemini` (LightRAG server) |
| `--judge-model` | `LLM_MODEL_CHEAP` | Model that scores the two answers |
| `--prices` | bundled `openai_prices.json` | USD per one million tokens, `{"model": {"input": n, "output": n}}` |
| `--output-dir` | `./data/eval/runs` | Parent of the timestamped run directory |
| `--working-dir` | `./data/eval/rag_storage` | Isolated LightRAG working directory |
| `--workspace` | `evaluation` | LightRAG workspace name |
| `--disable-rerank` | off | Query LightRAG with `enable_rerank=false` |
| `--ingest-only` | off | Ingest passages and exit |

### Datasets

The package redistributes none of these corpora. Download each one from its publisher and pass the file with `--data`. The loader accepts a JSON document or JSONL (one JSON object per line). Official releases can be used as they are published.

| `--dataset` | File you pass | Loader notes |
|---|---|---|
| `dragonball` | Optional. Cached at `./data/eval/datasets/dragonball_en.json` | Downloaded from the upstream JSONL and joined into one JSON file |
| `hotpotqa` | Official JSON or JSONL | Supporting titles come from `supporting_facts`. Context is the HotpotQA title-and-sentences list |
| `musique` | Official JSON or JSONL | Rows with `answerable: false` are skipped. Category is the id prefix before the first `_` |
| `morehopqa` | Official JSON or JSONL | Context uses the HotpotQA shape. Supporting titles come from the question decomposition |
| `fanoutqa` | Dev questions JSON or JSONL | Page text is read from `fanoutqa_pages.json` in the same directory |

DRAGONBall's upstream files are JSONL. HotpotQA and MoreHopQA are commonly one JSON array. MuSiQue is commonly JSONL. Either encoding works.

### Output

Each run writes a directory named `YYYYMMDD_HHMMSS` under `--output-dir`:

| File | Contents |
|---|---|
| `report.md` | Win rates, supporting-passage hit rate, latency, and estimated token cost. Several repeats add a pooled section and a per-repeat average |
| `results.json` | One record per question per repeat: answers, judgments, plan, usage, latency |
| `results.csv` | The same records as a table |
| `times.log` | Per-query timing |

The command prints the report path when it finishes.

### From Python

Loading and sampling are public. The CLI remains the supported way to isolate config, judge, and write the report.

```python
from lightrag_wrapper.evaluation import load_dataset, select_questions

questions = select_questions(
    load_dataset("hotpotqa", "./data/eval/datasets/hotpot_dev_distractor_v1.json"),
    limit=10,
    seed=0,
)
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests live in `tests/`. Coverage is collected for `lightrag_wrapper` and fails under 90%.

| Path | Role |
|---|---|
| `lightrag_wrapper/config.py` | `LightRAGConfig` and env-file loading |
| `lightrag_wrapper/adapter/` | `create_adapter()`, embedded SDK backend, HTTP server backend |
| `lightrag_wrapper/app.py` | FastAPI application |
| `lightrag_wrapper/llm/` | LiteLLM service and token usage |
| `lightrag_wrapper/evaluation/` | Dataset loaders, runner, judge, and report |
| `docker-compose.yaml` | Dev data services and LightRAG server |
| `docker-compose.prod.yaml` | Production wrapper plus LightRAG server |
| `env.example/` | Env templates |

## License

[MIT](LICENSE). LightRAG, Docling, Neo4j, and the evaluation corpora are covered by their own licenses.
