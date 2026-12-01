# simple-gemini-harness

A minimal, readable coding agent harness for **Gemini Neon (`gemini-4-neon`) on GCP Vertex AI**, built with **Bun**, **`@google/genai`**, four tools (`read`, `write`, `edit`, `bash`), and a **SQLite** session store (`bun:sqlite`).

For a full walkthrough covering the system prompt, JSON tool schemas, first turn API request, real raw Vertex AI responses (including `thought` and `thoughtSignature`), rendered transcript, and SQLite schema, read **[`BLOG.md`](./BLOG.md)**.

## Features

- **Vertex AI ready**: Uses `@google/genai` with Application Default Credentials (`vertexai: true`), defaulting to `gemini-4-neon` on the `global` endpoint.
- **Four focused tools**:
  - `read`: 1 indexed line reads with `offset`/`limit` pagination and directory listings.
  - `write`: Creates parent directories and writes UTF-8 files.
  - `edit`: Exact match replacement with ambiguity checks and `replace_all` support.
  - `bash`: Subprocess execution with timeouts and middle output truncation.
- **SQLite persistence (`bun:sqlite`)**: Stores `sessions`, verbatim `messages` (preserving `thought` and `thoughtSignature` across turns and process restarts), `tool_calls`, and raw `api_turns` request/response JSON with token counts.
- **Inspection first CLI**: Run prompts interactively or in single prompt mode, resume sessions, and inspect formatted transcripts or raw Vertex AI JSON payloads.

## Setup

1. Install [Bun](https://bun.sh).
2. Install dependencies:

```bash
bun install
```

3. Authenticate with GCP Application Default Credentials and configure your GCP project (env var, `.env` file copied from `.env.example`, `--project`, or `gcloud config set project`):

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
```

You can also copy `.env.example` to `.env` (Bun loads `.env` automatically and `.gitignore` excludes it).

Optional environment variables (defaults shown):

```bash
export GOOGLE_CLOUD_LOCATION="global"
export VERTEX_MODEL="gemini-4-neon"
export VERTEX_THINKING_LEVEL="LOW"   # MINIMAL | LOW | MEDIUM | HIGH
export HARNESS_DB=".harness.db"
```

## Usage

```bash
# Start interactive REPL (/history, /raw, /session, /quit)
bun run harness

# Run a single prompt
bun run harness -p "Inspect src/agent.ts and explain how tool calls are persisted."

# Show model thoughts and raw Vertex AI JSON live on stderr
bun run harness --show-thoughts --trace -p "Read package.json and list the scripts."

# Require interactive [y/N] confirmation before write, edit, or bash
bun run harness --confirm -p "Create hello.txt with 'hello world'."

# List saved sessions from SQLite
bun run harness sessions

# Inspect a saved session transcript
bun run harness inspect <session_id>

# Inspect verbatim Vertex AI JSON requests and responses for every turn
bun run harness inspect <session_id> --raw

# Resume an existing session in a new process
bun run harness --session <session_id> -p "Follow up on the previous step."

# Print the exact system prompt and Vertex AI tool schemas
bun run harness show-prompt
```

## Project Layout

```text
src/
  prompt.ts    System prompt builder
  tools.ts     Tool JSON schemas and read/write/edit/bash implementations
  vertex.ts    Thin @google/genai Vertex AI client wrapper
  db.ts        SQLite schema and SessionStore (bun:sqlite)
  agent.ts     Core multi turn tool calling loop
  format.ts    Transcript, session table, and raw JSON formatters
  cli.ts       CLI entry point (REPL, single prompt, sessions, inspect, show-prompt)
tests/
  tools.test.ts
  db.test.ts
  agent.test.ts
  vertex.test.ts
.env.example   Template for local Vertex AI environment variables
BLOG.md        Companion deep dive walkthrough with real captured Vertex AI traces
```

## Development

```bash
bun run typecheck
bun test
```

All unit tests run offline with a mocked `LlmClient` and temporary SQLite databases.
