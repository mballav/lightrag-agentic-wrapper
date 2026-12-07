# lightrag-agentic-wrapper

Agentic wrapper around [LightRAG](https://github.com/HKUDS/LightRAG). This first slice is the adapter layer: one Python API that can talk to **embedded** LightRAG (SDK in-process) or a **standalone LightRAG server** (REST), selected by `LIGHTRAG_MODE`.

## Layout

- `lightrag_wrapper/config.py` — `LightRAGConfig`, loaded from split env files
- `lightrag_wrapper/adapter/` — `create_adapter()`, embedded SDK backend, HTTP server backend
- `lightrag_wrapper/app.py` — FastAPI surface (`/ingest`, `/ingest/file`, `/ingest/status`, `/query`)
- `docker-compose.yaml` — wrapper app in **embedded** LightRAG mode (dev), plus Postgres, Milvus, and Neo4j
- `docker-compose.prod.yaml` — production stack: wrapper plus standalone LightRAG server
- `env.example/` — committed templates; copy to `env/` (gitignored)

## Configuration

Each setting lives in one file. `APP_ENV=dev` (default) or `APP_ENV=prod` selects the set. `LLM_PROFILE=openai` or `gemini` selects the LLM overlay. `LightRAGConfig.from_env()` loads the base files with first-value-wins, then the selected profile overlays replace the LLM settings. Gemini is not supported inside embedded LightRAG; that profile sets `LIGHTRAG_MODE=server`.

| File | What it owns |
|---|---|
| `env/stack/dev/` or `env/stack/prod/` | One credential file per data service. The wrapper and LightRAG server load `postgres.env`, `neo4j.env`, and `milvus.env`. `minio.env` is only for the Milvus and MinIO containers. |
| `env/lightrag-config/.env.{APP_ENV}` | Embedding, storage backends, host endpoints (`localhost`), parser, indexing, LightRAG server |
| `env/lightrag-config/.env.{APP_ENV}.{LLM_PROFILE}` | LLM binding, model, host, and key for that family |
| `env/wrapper/.env.{APP_ENV}` | Adapter mode, wrapper HTTP, ingest/query defaults, host filesystem paths, `LLM_PROFILE` |
| `env/wrapper/.env.{APP_ENV}.{LLM_PROFILE}` | Wrapper LLM models for that family. The Gemini file sets `LIGHTRAG_MODE=server` |

Compose does not copy those values. On `app` and the prod `lightrag` service, `environment` only replaces hostnames and paths that differ inside the Docker network (`postgres`, `neo4j://neo4j:7687`, `http://milvus:19530`, `http://docling:5001`, `/app/data/...`). `${APP_PORT}`, `${LLM_PROFILE}`, and the other `${...}` substitutions in the compose files read a project `.env` or the shell, not the split env files. Recreate the `lightrag` container after changing `LLM_PROFILE` so the server picks up the other family.

```
env.example/
  stack/dev/    postgres.env  neo4j.env  milvus.env  minio.env
  stack/prod/   postgres.env  neo4j.env  milvus.env  minio.env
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

Copy the templates into the gitignored `env/` tree, then fill in secrets:

```bash
# Windows
xcopy /E /I env.example env

# macOS / Linux
cp -R env.example env
```

Embedded and server stores are separate on disk. Document graph/KV/vector data now lives in Dockerized **Postgres**, **Milvus**, and **Neo4j**. The wrapper still has its own upload staging directory (`WRAPPER_UPLOAD_DIR`), which is not LightRAG's `INPUT_DIR`.

| Role | Variable | Default |
|---|---|---|
| KV store | `LIGHTRAG_KV_STORAGE` | `PGKVStorage` (Postgres) |
| Document status | `LIGHTRAG_DOC_STATUS_STORAGE` | `PGDocStatusStorage` (Postgres) |
| Vector store | `LIGHTRAG_VECTOR_STORAGE` | `MilvusVectorDBStorage` |
| Graph store | `LIGHTRAG_GRAPH_STORAGE` | `Neo4JStorage` (Bloom enabled) |
| Document parser | `LIGHTRAG_PARSER` | `*:docling;*:legacy` |
| Docling service | `DOCLING_ENDPOINT` | `http://127.0.0.1:5001` (Compose: `http://docling:5001`) |
| Wrapper API multipart staging | `WRAPPER_UPLOAD_DIR` | `./data/wrapper/uploads` → `/app/data/wrapper/uploads` |

LightRAG still uses `WORKING_DIR` / `INPUT_DIR` for pipeline scratch files. Compose mounts those plus `./data/wrapper/uploads`. Storage services persist in named Docker volumes.

Dev Compose waits for Docling, Postgres, Neo4j, and Milvus before starting the wrapper. Incoming `/ingest/file` bodies are written to `WRAPPER_UPLOAD_DIR` first, then ingested. Prod Compose starts the official LightRAG container against the same backends and points the wrapper at it.

PDFs and other laid-out documents are parsed by Docling (`LIGHTRAG_PARSER=*:docling;*:legacy`). Compose runs `docling-serve` (CPU image) and points the LightRAG server at `http://docling:5001`. A host-side LightRAG process uses `DOCLING_ENDPOINT=http://127.0.0.1:5001` with that service's published port. Plain-text extensions that Docling does not handle stay on LightRAG's legacy extractor.

Process environment variables still override file values. Optional paths: `STACK_ENV_FILE`, `LIGHTRAG_ENV_FILE`, `WRAPPER_ENV_FILE`.

Switching backends (wrapper file):

```env
LIGHTRAG_MODE=embedded
# or
LIGHTRAG_MODE=server
LIGHTRAG_SERVER_URL=http://127.0.0.1:9621
```

## Local run (embedded)

Start the storage containers first so Postgres, Milvus, and Neo4j are on localhost:

```bash
docker compose up -d postgres neo4j milvus milvus-etcd milvus-minio
```

Then run the wrapper:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
xcopy /E /I env.example env
set APP_ENV=dev
python -m lightrag_wrapper
```

The API listens on `APP_HOST`/`APP_PORT` (dev default `127.0.0.1:8000`).

```bash
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d "{\"text\":\"LightRAG is a graph-based RAG framework.\",\"source\":\"notes.txt\"}"
curl -X POST http://127.0.0.1:8000/ingest/file -F "files=@notes.txt" -F "files=@guide.md"
curl -X POST http://127.0.0.1:8000/ingest/status -H "Content-Type: application/json" -d "{\"track_ids\":[\"upload_20250729_170612_abc123\"]}"
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d "{\"query\":\"What is LightRAG?\"}"
```

`/query` rewrites the question, decomposes it into a DAG, and runs that plan. The response is newline-delimited JSON (`application/x-ndjson`). Each result node is one line, `{"id", "response", "references"}`, written as soon as that node finishes. The server does not sort or join those lines. Only `retrieve` nodes call LightRAG, and every retrieve asks for context only. The executor evaluates that context. It may search again a limited number of times when the evaluation asks for a different query, then it stops. A result retrieve then writes an answer from the final context, the subquery, and any parent outputs, and that answer is the line's `response`. A retrieve that is not a result keeps the context for later nodes and is not yielded. `filter`, `transform`, `aggregate`, `compare`, `assemble`, `evaluate`, and `synthesize` are one LLM step over the parent outputs. The mode router runs on the first search of each retrieve node. A follow-up search uses the mode from the evaluation. Routable modes: `local`, `global`, `hybrid`, `naive`, `mix` (fallback). If decomposition fails, `/query` streams one line for a context-only retrieval of the original question, with `"id": null`. A failure after streaming has started is a final `{"error": "..."}` line.

## Docker Compose

**Dev** (`docker compose up --build`) runs the LightRAG server, Postgres, Milvus, and Neo4j (Bloom). The server WebUI is at http://127.0.0.1:9621. `LLM_PROFILE` selects `env/lightrag-config/.env.dev.openai` or `.env.dev.gemini` for that container. The wrapper process reads `LIGHTRAG_MODE` from `env/wrapper/.env.dev`; the Gemini profile forces server mode.

```bash
xcopy /E /I env.example env
docker compose up --build
```

**Production** (`docker compose -f docker-compose.prod.yaml up --build`) is the same set of services, using `env/stack/prod` and `env/wrapper/.env.prod` (`LIGHTRAG_MODE=server`). It also starts the official LightRAG container. The WebUI is bound to localhost only. Run this file by itself.

```bash
docker compose -f docker-compose.prod.yaml up --build
```

Point leftover file-scratch dirs at a host disk with a project `.env` (Compose interpolation):

```env
LIGHTRAG_RAG_STORAGE=/var/lib/lightrag/rag_storage
LIGHTRAG_INPUTS=/var/lib/lightrag/inputs
WRAPPER_UPLOADS=/var/lib/wrapper/uploads
```

- Wrapper API: http://localhost:8000
- LightRAG server / WebUI: http://127.0.0.1:9621
- Neo4j Bloom: http://127.0.0.1:7474/bloom/ (bolt: `neo4j://127.0.0.1:7687`, user from `env/stack/dev/neo4j.env`)
- Postgres: `127.0.0.1:5432` (user and database from `env/stack/dev/postgres.env`)
- Milvus: `http://127.0.0.1:19530` (root user and password from `env/stack/dev/milvus.env`)

Neo4j uses the Enterprise image with Bloom and a 30-day evaluation agreement (`NEO4J_ACCEPT_LICENSE_AGREEMENT=eval`). Drop a Bloom license into `./licenses` (mounted at `/licenses`) if you have one.

A host-side `python -m lightrag_wrapper` uses `localhost` from `env/lightrag-config` and the passwords from `env/stack/dev`. Start the storage services first (`docker compose up postgres neo4j milvus milvus-etcd milvus-minio`).

If the LLM or embedding endpoint runs on the host (for example Ollama), use `host.docker.internal` in `LLM_BINDING_HOST` / `EMBEDDING_BINDING_HOST`.

## Using the adapter in code

```python
import asyncio
from lightrag_wrapper import LightRAGConfig, create_adapter

async def main():
    config = await LightRAGConfig.from_env()
    async with create_adapter(config) as rag:
        await rag.ingest_files(["notes.txt", "guide.md"])
        status = await rag.ingest_status(["upload_20250729_170612_abc123"])
        print(status)
        result = await rag.query("What is this about?", mode="mix")
        print(result.response)

asyncio.run(main())
```

## LLM service (LiteLLM)

`lightrag_wrapper.llm.LLMService` routes chat, embeddings, images, audio, rerank, moderation, and Responses-API calls through [LiteLLM](https://docs.litellm.ai/), using the same `LLM_*` / `EMBEDDING_*` env vars as LightRAG. Embedded mode wires this service into the LightRAG SDK as `llm_model_func` / `embedding_func` (server mode still uses the standalone LightRAG process for model calls).

LiteLLM has built-in `num_retries` for completion/responses, but coverage is uneven for other APIs. The service therefore applies a uniform tenacity policy (retries + exponential backoff) to every operation and disables LiteLLM's inner retries to avoid double-retrying.

```python
from lightrag_wrapper import LLMService, LightRAGConfig

config = await LightRAGConfig.from_env()
llm = LLMService(config)

# Chat
resp = await llm.complete(prompt="Summarize LightRAG in one sentence.")

# Embeddings
emb = await llm.embed(["doc one", "doc two"])

# Any LiteLLM operation by name (kwargs forwarded as-is)
out = await llm.invoke("rerank", query="q", documents=["a", "b"])
```

Reliability knobs (in `env/lightrag-config`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_NUM_RETRIES` | `3` | Total attempts per call |
| `LLM_RETRY_STRATEGY` | `exponential_backoff_retry` | Or `constant_retry` |
| `LLM_RETRY_MIN_WAIT` | `1` | Min backoff seconds |
| `LLM_RETRY_MAX_WAIT` | `10` | Max backoff seconds |
| `LLM_DROP_PARAMS` | `true` | Drop unsupported OpenAI params |
