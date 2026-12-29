# LLMvp - Local Language Model Server

A high-performance Graphql (Strawberry) server for local LLMs with static knowledge base support, batched decoding of concurrent requests, and efficient token handling.

## ✨ Features

- **GraphQL API**: Primary interaction method with subscriptions for streaming
- **OpenAI Compatibility Shim**: Optional REST endpoints for existing OpenAI integrations
- **Static Knowledge Base**: Memory-mapped token storage for large context windows
- **Batched decode engine**: concurrent requests share ONE llama context, one decode step carrying a token per stream (`inference/batched_engine.py`; the memory profile is the config's `cache_strategy`). The pool decode mode (a context per slot) was removed on 2026-12-11.
- **Streaming Support**: Real-time token-by-token response streaming
- **Vision (mtmd)**: Images as a first-class request type — the GraphQL
  `visionCompletion` mutation (the only vision route; the REST shim serves
  text only). The projector binds the resident model (no second weight
  load) and serves from a private single-sequence context the batched engine
  never sees, so the text path is untouched. Off unless `model.mmproj_path` is set.
- **Its own llama.cpp binding**: `ouro_llama` (`ouro_llama/`), a C shim built against one llama.cpp tree into a
  bundle under `~/llmvp_backends/` (`llmvp.py --build-bundle`); a config runs on the machine's default bundle
  (`~/llmvp_backends/default`) unless it names one (`model.ouro_bundle`). The llama-cpp-python fork LLMVP ran on
  before was removed on 2026-12-11 (the binding choice, `model.llama_backend`, is refused by name). A new bundle is
  gated by `llmvp.py --ppl-gate` and `--stream-gate` (ouro against the tree's own tools) and `--parity --bundle
  <new> --against-bundle <trusted>` (LLMVP's scenarios): `configs/reference.yaml`, the llama.cpp binding block.
- **Configuration-Driven**: YAML-based configuration system
- **Jinja Template Integration**: Flexible chat formatting with template support

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv)
- an `ouro_llama` bundle for the machine (`uv run llmvp.py --build-bundle --help`), linked as
  `~/llmvp_backends/default`

### Installation

```bash
# Install dependencies using uv
uv sync
```

### Configuration

1. **Set up your configuration**:
   - Download a local LLM model using huggingface, `gemma3-1b` for example
   - Create a configuration file for the model in the `./configs` directory
   - Write the name of your config file (`gemma3-1b`) into `active_config.txt` in the project root. This points to
     `./configs/gemma3-1b.yaml`. The file is this machine's own (gitignored) and no model is chosen without it: the
     server, `--prep` and `--collect-training` refuse until it names one

2. **Prepare static context** (if using a static knowledge base):
```bash
uv run llmvp.py --prep
```
This creates a static token binary at your specified location. For example `./data/gemma3-1b.tokens.bin`

3. **Start the server**:

```bash
uv run llmvp.py
# or for background operation (waits for pool ready):
uv run llmvp.py --backend
```

The `--backend` flag starts the server in the background and waits for the Llama pool to be fully warmed up before releasing the terminal:
```
lah-rb@lahrbsMacStudio llmvp % uv run llmvp.py --backend
✅ Server started in background (PID: 84271)
✅ Llama pool ready (1 instance(s))
lah-rb@lahrbsMacStudio llmvp %
```

### Updating more than one machine

Update and restart every LLMVP server first, the agents that ask it after.
An agent asks for the fields of its own version, and an older server refuses the whole request.

## 📦 Project Structure

```
llmvp/
├── api/                  # FastAPI application and endpoints
│   ├── main.py           # Main application entry point
│   ├── graphql_api.py    # GraphQL API with Strawberry (PRIMARY)
│   └── rest_api.py       # OpenAI-compatible REST shim (optional)
├── core/                 # Core system components
│   ├── config.py         # Configuration management
│   └── models.py         # Data models (future)
├── inference/            # LLM inference logic
│   ├── backends/llama_cpp_backend.py  # the backend: model load, seats, health
│   ├── batched_engine.py # the batched decode engine
│   ├── tokenizer.py      # Tokenization utilities
│   └── template_engine.py# Chat template rendering
├── preprocessing/        # Static context processing
│   ├── cli.py            # CLI tool for token preparation
│   └── static_tokens.py  # Memory-mapped token management
├── configs/              # Configuration files
│   └── *.yaml            # Model-specific configurations
├── tests/                # Unit Tests
│   └── test_*.py         # Function Testing Suites
├── templates/            # Jinja2 chat templates
│   └── *.jinja           # Template files
├── data/                 # Generated token files
│   └── *.tokens.bin      # Memory-mapped token buffers
|──llmvp.py               # Cli Entry
|
└── README.md             # This file
```

## 🎯 GraphQL API (Standard)

**GraphQL is the primary and recommended way to interact with LLMvp.** It provides rich querying capabilities, real-time subscriptions for streaming, and a strongly-typed schema.

The GraphQL endpoint is available at `http://localhost:8000/graphql` with an interactive Apollo Sandbox IDE.

### GraphQL Schema

**Queries:**
- `health: HealthStatus!` - Health check
- `completion(request: CompletionRequest!): CompletionResponse!` - Non-streaming completion
- `peek(requestId: String, tail: Int, recent: Boolean): [GenerationPeek!]!` - What generations in flight have produced so far, split into `thinking` and `answer` (`now` says which one the latest text is in); `recent` adds the last few finished ones. CLI: `ouroboros.py llmvp peek [--follow] [--tail N]`
- `thinking(requestId: String): ThinkingResponse!` - The thinking of a generation, live while it runs
```bash
curl -X POST https://kippa.kipukas.us/graphql -H "Content-Type: application/json" -d '{"query": "query { health { status poolSize availableInstances } }"}'
curl -X POST http://localhost:8008/graphql -H "Content-Type: application/json" -d '{"query": "query { peek(tail: 400) { requestId state now thinkingChars answerChars thinking answer } }"}'
```

**Mutations:**
- `createCompletion(request: CompletionRequest!): CompletionResponse!` - Non-streaming completion
```bash
curl -X POST http://localhost:8000 -H "Content-Type: application/json" -d '{"query": "query { completion(request: { prompt: \"Hello!\", maxTokens: 50, temperature: 0.7 }) { text tokensGenerated finished } }"}'
```

**Subscriptions:**
- `streamCompletion(request: CompletionRequest!): CompletionChunk!` - Real-time streaming tokens (requires programatic handling of websockets)

### GraphQL Schema Examples

**Health Check:**
```graphql
query {
  health {
    status
    poolSize
    availableInstances
  }
}
```

**Completion:**
```graphql
query {
  completion(request: {
    prompt: "Hello, how are you?",
    maxTokens: 100,
    temperature: 0.7
  }) {
    text
    tokensGenerated
    finished
  }
}
```

**Streaming (Subscription):**
```graphql
subscription {
  streamCompletion(request: {
    prompt: "Tell me a story",
    maxTokens: 200,
    temperature: 0.8
  }) {
    text
    isComplete
  }
}
```

## 🔌 OpenAI Compatibility Shim (Optional)

For existing services that expect OpenAI's REST API, you can enable a minimal compatibility layer by setting `app.openai_shim: true` in your configuration.

> **Note:** New integrations/capabilities should use the GraphQL API.

### Enabling the Shim

Add to your config file:
```yaml
app:
  host: "0.0.0.0"
  port: 8000
  openai_shim: true  # Enable OpenAI-compatible REST endpoints
```

When enabled, the following endpoints are available:
- `POST /v1/completions` - OpenAI-compatible completion endpoint
- `POST /v1/chat/completions` - chat-shaped messages (non-streaming, text only)
- `GET /v1/models` - the active model plus any hot secondaries

The shim serves text only. Vision is served through the GraphQL
`visionCompletion` mutation (`POST /graphql`); it requires `model.mmproj_path`,
and image *paths* additionally require `model.vision_image_roots` (empty =
paths refused, base64 data URIs only). A `/v1/chat/completions` request that
carries an image part is refused with a 400 naming `visionCompletion`. The REST
vision routes (`POST /v1/vision`, images on `/v1/chat/completions`) were removed
on 2026-12-04.

### REST Streaming Example

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Who are you in a nutshell?",
    "stream": true,
    "max_tokens": 50
  }'
```

## 🔧 Configuration

Configuration files are stored in the `./configs/` directory. Each model should have its own YAML configuration file.

### GraphQL Security Limits

The GraphQL API ships with configurable limits to protect against deeply nested or overly complex queries. You can tune these in your model config:

```yaml
graphql:
  max_query_depth: 10
  max_aliases: 50
  introspection_enabled: true
```

If `introspection_enabled` is set to `false`, schema introspection is disabled (recommended for production).

The document's length is limited on the public face only (`app.public: true`): `app.public_query_tokens` (default 200) is the most GraphQL tokens a document may hold, and a longer one is refused before it is validated. There is no `graphql.max_tokens`: strawberry's async path never applied it, and a config that states it is refused at load.
