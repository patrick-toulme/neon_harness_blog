# How a Coding Agent Harness Works: Building a Harness for Gemini Neon on Vertex AI

This blog post was a collaboration between Gemini Neon and Patrick Toulme. 

IMPORTANT: This blog post uses the Gemini Vertex API at API pricing. Do not attempt to use any Antigravity quota or authentication with this blog, as that is a violation of the terms of service.

A coding agent feels mysterious until you open the hood and look at the HTTP payloads. Underneath every terminal agent is a surprisingly small loop:

1. Send a system prompt, a list of JSON tool schemas, and the conversation history to a stateless LLM API.
2. Parse the JSON response.
3. If the model returned one or more tool calls, run them locally, append the outputs to the conversation history, and call the API again.
4. If the model returned plain text with no tool calls, show it to the user and stop.

This repository implements that entire loop in about 1,600 lines of TypeScript across seven small files using [Bun](https://bun.sh), the official [`@google/genai`](https://www.npmjs.com/package/@google/genai) SDK targeting **Gemini Neon (`gemini-4-neon`) on GCP Vertex AI**, four local tools (`read`, `write`, `edit`, `bash`), and a **SQLite database** (`bun:sqlite`) that stores every session, message, tool execution, and raw API payload.

Rather than describing the architecture in the abstract, this walkthrough opens up a real run (`session 8fd8be35`) captured live against `gemini-4-neon` on Vertex AI. We will inspect five concrete artifacts in order:

1. The exact **system prompt**
2. The exact **tool declarations** (`read`, `write`, `edit`, `bash`)
3. The **first turn API request** sent to Vertex AI
4. What **raw Gemini Neon API responses** actually look like on the wire (including `thought`, `functionCall`, `thoughtSignature`, and `usageMetadata`)
5. The resulting **full transcript** and **SQLite database** that makes session resume and post mortem inspection trivial

---

## The Architecture at a Glance

![How the Coding Agent Harness Loop Works](./docs/images/architecture-loop.png)

Every component maps to one small file in `src/`:

| File | Responsibility |
| --- | --- |
| `src/prompt.ts` | Builds the `systemInstruction` text with workspace context (`cwd`, OS, date) |
| `src/tools.ts` | Declares JSON schemas and implements `read`, `write`, `edit`, and `bash` |
| `src/vertex.ts` | Configures `@google/genai` for GCP Vertex AI (`global` endpoint) and strips transport headers |
| `src/db.ts` | SQLite store (`sessions`, `messages`, `tool_calls`, `api_turns`) using `bun:sqlite` |
| `src/agent.ts` | The agent loop: load history, call Vertex, persist response, execute tools, repeat |
| `src/format.ts` | Renders human readable transcripts and raw JSON turn dumps |
| `src/cli.ts` | CLI for interactive REPL, single prompt runs, `sessions`, `inspect`, and `show-prompt` |

For the walkthrough below, we created a tiny workspace in `/tmp/demo-app` with two files: a buggy cart calculator and a failing Bun test.

```ts
// /tmp/demo-app/cart.ts
export interface CartItem {
  name: string;
  priceCents: number;
  qty: number;
}

export function calculateTotalCents(items: CartItem[], discountPercent = 0): number {
  const subtotal = items.reduce((sum, item) => sum + item.priceCents * item.qty, 0);
  return Math.round(subtotal * (1 + discountPercent / 100));
}
```

```ts
// /tmp/demo-app/cart.test.ts
import { expect, test } from "bun:test";
import { calculateTotalCents } from "./cart.ts";

test("applies percentage discount to cart subtotal", () => {
  const items = [
    { name: "Notebook", priceCents: 1200, qty: 2 },
    { name: "Pen", priceCents: 300, qty: 2 },
  ];
  expect(calculateTotalCents(items, 10)).toBe(2700);
});
```

Then we ran one command:

```bash
bun run harness \
  --cwd /tmp/demo-app \
  --db /tmp/demo-app/harness.db \
  --thinking LOW \
  -p "The test in cart.test.ts is failing. Inspect the files, fix the bug in cart.ts, and re-run bun test to verify."
```

Let us look at everything that went over the wire.

---

## 1. The System Prompt

The system prompt is the static policy sent alongside every API call in `systemInstruction`. You can inspect what this harness generates at any time with `bun run harness show-prompt`.

Here is the exact text built by `src/prompt.ts` for `/tmp/demo-app`:

```text
You are a concise, careful coding agent operating inside a local workspace.

You have four tools:
- read: Read a file with line numbers (or list a directory). Always read a file before editing it.
- edit: Make an exact string replacement in an existing file. Include enough surrounding context so old_string matches once.
- write: Create a new file or overwrite an existing file when replacing most of its contents.
- bash: Run a shell command in the workspace to inspect files, search, build, or run tests.

Rules:
- Ground every claim in actual tool output. Never guess file contents or command results.
- Prefer read, edit, and write over shell redirections when inspecting or modifying files.
- Keep edits minimal and verify your changes by running tests or checks with bash when possible.
- If a tool returns an error, inspect the error and adjust your next action instead of repeating the same call.
- When the task is complete, respond directly with a short summary of what you observed or changed.

Environment:
- Working directory: /tmp/demo-app
- Platform: darwin
- Date: 2026-11-30
```

A good minimal system prompt does three jobs and stops there:

1. **Tool contract**: It states what the four tools are for and nudges the model toward `read` before `edit`, and toward dedicated file tools instead of brittle shell heredocs.
2. **Grounding discipline**: Telling the model to ground claims in real tool output and adapt when a tool returns an error cuts down on hallucinated paths and retry loops.
3. **Runtime environment**: Passing `cwd`, `platform`, and `date` saves the model an exploratory turn just to figure out where it is running.

Notice that we also save `system_prompt` into the `sessions` table in SQLite when a session starts. If you resume the session tomorrow from a different directory, it keeps the original prompt and working directory rather than shifting context mid conversation.

---

## 2. The Tools (`read`, `write`, `edit`, `bash`)

A model cannot touch your filesystem or run tests on its own. It can only emit structured JSON asking the harness to run a declared function. Four tools are enough for real software engineering work:

- **`read`**: Returns 1 indexed numbered lines with `offset` and `limit` pagination, and falls back to listing sorted entries when given a directory path.
- **`write`**: Creates parent directories automatically and writes complete UTF-8 text. Having a dedicated `write` tool keeps the model from trying to escape multiline files through `cat << 'EOF'` in `bash`.
- **`edit`**: Performs an exact substring replacement (`old_string` -> `new_string`). It fails explicitly if `old_string` is missing or matches more than once (unless `replace_all: true`), preventing silent wrong line edits. It also avoids `String.prototype.replace` so literal `$&` or `$1` sequences in code are never corrupted.
- **`bash`**: Runs `bash -c <command>` in the workspace directory with a hard timeout (`timeout_ms`, default 30s) and middle truncation (`MAX_BASH_OUTPUT_CHARS = 16000`) so a noisy command cannot blow out the context window. Non zero exit codes are returned normally inside `output` (`exit_code: 1\nstdout:...`) because a failing test is data the model needs, not a tool crash.

Here is the exact JSON schema array (`src/tools.ts`) sent to Vertex AI in the `tools` field:

```json
{
  "functionDeclarations": [
    {
      "name": "read",
      "description": "Read a text file with 1 indexed line numbers, or list entries when the path is a directory.",
      "parametersJsonSchema": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "File or directory path, relative to the working directory or absolute."
          },
          "offset": {
            "type": "integer",
            "description": "1 indexed starting line number (default: 1)."
          },
          "limit": {
            "type": "integer",
            "description": "Maximum number of lines to return (default: 200, max: 1000)."
          }
        },
        "required": ["path"]
      }
    },
    {
      "name": "write",
      "description": "Create a new file or overwrite an existing file with the provided UTF-8 text content. Creates parent directories automatically.",
      "parametersJsonSchema": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "Target file path, relative to the working directory or absolute."
          },
          "content": {
            "type": "string",
            "description": "Complete text content to write to the file."
          }
        },
        "required": ["path", "content"]
      }
    },
    {
      "name": "edit",
      "description": "Replace an exact substring in an existing file. Fails if old_string is not found or matches multiple locations unless replace_all is true.",
      "parametersJsonSchema": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "Path to the existing file to modify."
          },
          "old_string": {
            "type": "string",
            "description": "Exact text to locate in the file (must not include line number prefixes)."
          },
          "new_string": {
            "type": "string",
            "description": "Replacement text (must differ from old_string)."
          },
          "replace_all": {
            "type": "boolean",
            "description": "Replace every occurrence of old_string instead of requiring a unique match (default: false)."
          }
        },
        "required": ["path", "old_string", "new_string"]
      }
    },
    {
      "name": "bash",
      "description": "Run a shell command with bash in the workspace working directory and return exit_code, stdout, and stderr.",
      "parametersJsonSchema": {
        "type": "object",
        "properties": {
          "command": {
            "type": "string",
            "description": "The bash command to execute."
          },
          "timeout_ms": {
            "type": "integer",
            "description": "Execution timeout in milliseconds (default: 30000, max: 120000)."
          }
        },
        "required": ["command"]
      }
    }
  ]
}
```

In `@google/genai`, passing standard JSON Schema via `parametersJsonSchema` avoids translating schemas into Vertex specific uppercase `Type` enums by hand.

---

## 3. The First Turn Request (What Hits Vertex AI)

To call Gemini Neon on GCP Vertex AI, `src/vertex.ts` initializes the official SDK with Application Default Credentials (`gcloud auth application-default login`):

```ts
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
  vertexai: true,
  project: process.env.GOOGLE_CLOUD_PROJECT,
  location: "global",
});
```

When `location` is `"global"`, `@google/genai` routes requests to the global host (`https://aiplatform.googleapis.com`, rather than `https://<region>-aiplatform.googleapis.com`):

```text
POST https://aiplatform.googleapis.com/v1beta1/projects/{PROJECT_ID}/locations/global/publishers/google/models/gemini-4-neon:generateContent
Authorization: Bearer <ADC access token>
Content-Type: application/json
```

On **Turn 1**, `contents` has only one message (the user prompt). Combined with `systemInstruction`, `tools`, and `generationConfig.thinkingConfig`, here is the exact request payload logged by our harness (`bun run harness inspect 8fd8be35 --raw`):

```json
{
  "model": "gemini-4-neon",
  "systemInstruction": {
    "parts": [
      {
        "text": "You are a concise, careful coding agent operating inside a local workspace.\n\nYou have four tools:\n- read: Read a file with line numbers (or list a directory). Always read a file before editing it.\n- edit: Make an exact string replacement in an existing file. Include enough surrounding context so old_string matches once.\n- write: Create a new file or overwrite an existing file when replacing most of its contents.\n- bash: Run a shell command in the workspace to inspect files, search, build, or run tests.\n\nRules:\n- Ground every claim in actual tool output. Never guess file contents or command results.\n- Prefer read, edit, and write over shell redirections when inspecting or modifying files.\n- Keep edits minimal and verify your changes by running tests or checks with bash when possible.\n- If a tool returns an error, inspect the error and adjust your next action instead of repeating the same call.\n- When the task is complete, respond directly with a short summary of what you observed or changed.\n\nEnvironment:\n- Working directory: /tmp/demo-app\n- Platform: darwin\n- Date: 2026-11-30"
      }
    ]
  },
  "tools": [
    {
      "functionDeclarations": [
        { "name": "read", "...": "(full schema from section 2)" },
        { "name": "write", "...": "(full schema from section 2)" },
        { "name": "edit", "...": "(full schema from section 2)" },
        { "name": "bash", "...": "(full schema from section 2)" }
      ]
    }
  ],
  "contents": [
    {
      "role": "user",
      "parts": [
        {
          "text": "The test in cart.test.ts is failing. Inspect the files, fix the bug in cart.ts, and re-run bun test to verify."
        }
      ]
    }
  ],
  "generationConfig": {
    "thinkingConfig": {
      "includeThoughts": true,
      "thinkingLevel": "LOW"
    }
  }
}
```

Everything the model knows on Turn 1 fits in that single JSON document. There is no server side session state: on every subsequent turn, the harness resends `systemInstruction`, `tools`, and the entire growing `contents` array.

---

## 4. What Raw LLM API Responses Look Like

This is the part most agent tutorials gloss over. Seeing the verbatim JSON returned by Vertex AI makes the loop mechanics immediately clear, and exposes four Vertex and Gemini Neon behaviors you must handle correctly.

### Turn 1 Raw Response (Parallel Tool Calls)

Here is the real JSON body returned by `gemini-4-neon` for Turn 1 (with SDK HTTP transport headers stripped):

```json
{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [
          {
            "text": "**My Thought Process for Analyzing `cart.ts` and `cart.test.ts`**\n\nOkay, my primary objective here is to gain a comprehensive understanding of the `cart` module's functionality and its associated test suite. To do this efficiently, I'm going to dive into both `cart.ts` and `cart.test.ts` concurrently. Reading them side-by-side will allow me to immediately see how the implementation in `cart.ts` is being exercised and validated by the tests in `cart.test.ts`. This parallel processing should highlight the intended behavior, edge cases, and overall robustness of the code. If it proves necessary, I'll refer to the directory structure to contextualize these files within the project, but my initial approach is to directly analyze the content of both files to infer their relationship and purpose.\n\n",
            "thought": true
          },
          {
            "functionCall": {
              "name": "read",
              "args": {
                "path": "cart.ts"
              },
              "id": "call_247711730198188211"
            },
            "thoughtSignature": "AY89a1/P/4Yz5CXoBjbEZeWSgHhUQj0CQAGM7IciO/psjaKOfOlkUN2AZh6np4dE5psYlCzILV86SaFOs5RK8YBE61dFlgmkCp96mchD2gUDH90lgrrM/XmuFye3IljSQMhs1r2ebUkrIkijw275EevjpPQKYf7So3LGRGTZpRznggphIOZT0PBmFLVrlNMXJ7hGMNHhfMecKXHke6K/ply6r42y4XMd64IkjJt+5mUBBoBIhwpbe8PM1WK7W63YE9zK768VrAH7811My4/8lb0bWKZUMaJOB4c/4SsVlpQM6bBFru9NdHZT2DHU0K/f0DG7/KZ+ZkcoAfD8cikmZi+q57cgiq0sSN6hlS87JoshxNEOlQ=="
          },
          {
            "functionCall": {
              "name": "read",
              "args": {
                "path": "cart.test.ts"
              },
              "id": "call_247711730198191182"
            }
          }
        ]
      },
      "finishReason": "STOP"
    }
  ],
  "createTime": "2026-11-30T20:20:41.075782Z",
  "modelVersion": "gemini-4-neon",
  "responseId": "mdoNa4bQBIWXjNsPxqKiWA",
  "usageMetadata": {
    "promptTokenCount": 854,
    "candidatesTokenCount": 39,
    "totalTokenCount": 934,
    "trafficType": "ON_DEMAND",
    "promptTokensDetails": [
      { "modality": "TEXT", "tokenCount": 854 }
    ],
    "candidatesTokensDetails": [
      { "modality": "TEXT", "tokenCount": 39 }
    ],
    "thoughtsTokenCount": 41
  }
}
```

Look closely at five details in that raw JSON:

1. **`thought: true` sits on a `text` part.** If your code naively joins every `part.text`, you will leak the model's internal thought summary into the assistant reply. Always check `if (part.thought)` separately from `!part.thought && part.text`.
2. **Parallel tool calls come back as multiple `functionCall` parts in one `parts` array.** Here the model asked to `read` both `cart.ts` and `cart.test.ts` in a single turn. Each call carries a server generated `id` (`call_247711730198188211`, `call_247711730198191182`).
3. **`thoughtSignature` is attached to the first `functionCall` part.** For Gemini reasoning models on Vertex AI, this opaque base64 blob encodes the encrypted reasoning state needed on the next turn. If you reconstruct `Content` by copying only `{ functionCall }` and dropping `thoughtSignature`, multi turn tool calling breaks or degrades. Storing `candidate.content` verbatim avoids this bug completely.
4. **`finishReason` is `"STOP"`, even when calling tools.** Unlike APIs that return `"tool_calls"` or `"tool_use"`, Vertex AI Gemini returns `"STOP"`. Your agent loop must check whether `candidate.content.parts` contains any `functionCall` parts, not branch on `finishReason`.
5. **Token accounting splits output and thinking.** Look at `usageMetadata`: `promptTokenCount (854) + thoughtsTokenCount (41) + candidatesTokenCount (39) = totalTokenCount (934)`.

### Feeding Tool Results Back on Turn 2

The harness executes both `read` calls locally (1ms and 0ms) and appends two entries to `contents`:

1. The verbatim `role: "model"` turn from Turn 1 (including `thoughtSignature`).
2. A single `role: "user"` turn containing one `functionResponse` part per `functionCall`, echoing each `id` and `name`:

```json
{
  "role": "user",
  "parts": [
    {
      "functionResponse": {
        "id": "call_247711730198188211",
        "name": "read",
        "response": {
          "output": "1: export interface CartItem {\n2:   name: string;\n3:   priceCents: number;\n4:   qty: number;\n5: }\n6: \n7: export function calculateTotalCents(items: CartItem[], discountPercent = 0): number {\n8:   const subtotal = items.reduce((sum, item) => sum + item.priceCents * item.qty, 0);\n9:   return Math.round(subtotal * (1 + discountPercent / 100));\n10: }\n11: "
        }
      }
    },
    {
      "functionResponse": {
        "id": "call_247711730198191182",
        "name": "read",
        "response": {
          "output": "1: import { expect, test } from \"bun:test\";\n2: import { calculateTotalCents } from \"./cart.ts\";\n3: \n4: test(\"applies percentage discount to cart subtotal\", () => {\n5:   const items = [\n6:     { name: \"Notebook\", priceCents: 1200, qty: 2 },\n7:     { name: \"Pen\", priceCents: 300, qty: 2 },\n8:   ];\n9:   expect(calculateTotalCents(items, 10)).toBe(2700);\n10: });\n11: "
        }
      }
    }
  ]
}
```

Vertex AI expects the `response` object inside `functionResponse` to use an `"output"` key on success and an `"error"` key when the tool fails (for example, a missing file or a declined confirmation prompt).

### Turn 2 Raw Response (Calling `edit`)

With both files now in `contents`, `gemini-4-neon` spots the inverted sign on line 9 of `cart.ts` and emits an `edit` call:

```json
{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [
          {
            "text": "**Oh, a bug in the cart calculation!**\n\nLooking at `cart.ts` on line 9, I'm seeing a critical error. It appears the logic for applying discounts is inverted. Instead of *reducing* the subtotal by the discount percentage, it's actually *increasing* it. The line `return Math.round(subtotal * (1 + discountPercent / 100));` is adding `discountPercent / 100` when it should be subtracting it.\n\nFor instance, with a subtotal of 3000 (calculated from `1200*2 + 300*2`), a 10% discount should logically result in 2700. The current implementation, however, would calculate `3000 * (1 + 10 / 100)`, yielding 3300. That's definitely not a discount!\n\nMy immediate thought is to correct this in `cart.ts` by changing the `+` to a `-`. After that, the crucial next step is to run `bun test` to ensure this fix doesn't introduce any regressions and that the cart calculations are now behaving as expected.\n\n",
            "thought": true
          },
          {
            "functionCall": {
              "name": "edit",
              "args": {
                "path": "cart.ts",
                "old_string": "  return Math.round(subtotal * (1 + discountPercent / 100));",
                "new_string": "  return Math.round(subtotal * (1 - discountPercent / 100));"
              },
              "id": "call_14844529578920770620"
            },
            "thoughtSignature": "AY89a190Zds9dPYMNhs3BhClofZ+m1GSZV/M52I2BWPHMWb3tHDcninlgjXq8A/Z2AQVSsL7275uf1NFclFjlO+o1BW0rk09Lt2nNG47FZlIKTbqRWJH9UMFWD5jg0Jb/VbXNHRbJ+Yg7s3mwI2qezl7ikUTYcqg/h4Fte60RQvlFfnYXRREealB7aOcQnDs83k5GTxhVDgkzGgJgGabd9hHGr1ooMETpiDLPt2YpzC70aaTEVaQrONEf/P+ujhaD/IKH/O54iBTcW5WBLEnfQmSc3NlQpGVhjVtvBYlbgX9Vb/u3tlTU51tIUmG/N3J2B+a/jyYMC2FPiwnEYYtAQaQCGtki5Hx5PFQjP0rQHGzjdn6bKEn7Ps5JkmTmTzo6zusmKTmw3e9eXICcC9RR4qySoKXssZdWlsXw+/Fe4gzf3sfx4FO0/HBXDNsH5RvBquT3Ot/QTaddZ+/3Lk9RHV+UWAN1PZBrbhkx6v7B3SaQ+VVwWTUcWCMWkV7jwkLxAiB5IMam7EUFgXLEkzrpiZWoYyW1Gloa/mZ8Ukgbcg6we2kWKs1/vAISjUx9A=="
          }
        ]
      },
      "finishReason": "STOP"
    }
  ],
  "createTime": "2026-11-30T20:21:09.079111Z",
  "modelVersion": "gemini-4-neon",
  "responseId": "tdoNa4fqBJuZvfIP87CMyAo",
  "usageMetadata": {
    "promptTokenCount": 1241,
    "candidatesTokenCount": 71,
    "totalTokenCount": 1440,
    "trafficType": "ON_DEMAND",
    "promptTokensDetails": [
      { "modality": "TEXT", "tokenCount": 1241 }
    ],
    "candidatesTokensDetails": [
      { "modality": "TEXT", "tokenCount": 71 }
    ],
    "thoughtsTokenCount": 128
  }
}
```

### Turn 4 Raw Response (Terminating the Loop)

On Turn 3 the model calls `bash` with `{"command": "bun test"}` and gets back `exit_code: 0` (`1 pass, 0 fail`). On Turn 4 it emits a response with **zero `functionCall` parts**:

```json
{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [
          {
            "text": "**My Internal Monologue: A Concise Review and Synthesis**\n\nAlright, I've just completed a thorough review, and I'm pleased to report that every element has been meticulously examined and confirmed. The data is sound, the processes are robust, and the outcomes are validated. Given this state of absolute clarity and certainty, my next step is to distill this comprehensive understanding into a summary that is both precise and efficient. I'm aiming for a concise representation of my findings, one that leverages the established integrity of the information at hand. My focus now is on capturing the essence of what I've verified, presenting it in a manner that is direct and to the point, reflecting the confidence I have in the completeness and accuracy of the work completed.\n\n",
            "thought": true
          },
          {
            "text": "Fixed the discount calculation in `cart.ts` (line 9), changing `1 + discountPercent / 100` to `1 - discountPercent / 100` so discounts are subtracted from the subtotal rather than added.\n\nVerified with `bun test`: 1 pass, 0 fail.",
            "thoughtSignature": "AY89a18FMjwlgS2kGBnHx/GBJHvDyRv4RbrN9pKNl7UO1PEVM8Z6d37qotATNn5qDd63YsKINsn3CqcDc8WYMq4Wo+tG2C+4IGIQCtCmsjD1mbF1Qe9kbyOAukbtx1eFjNt+jB/hRJtnVZsVNxN6GgMZ0LQlh36cjLmjSbvJWOnhp3xO8axGTe+BDJNX2By43djKR5rYeN2JaCB42/VTxE5zNLDzITv8RSFu63oXmUcgwRGERpnw0IUl74tH7g=="
          }
        ]
      },
      "finishReason": "STOP"
    }
  ],
  "createTime": "2026-11-30T20:23:44.380682Z",
  "modelVersion": "gemini-4-neon",
  "responseId": "UNsNa4qeF6iej8MPo7KXcA",
  "usageMetadata": {
    "promptTokenCount": 1581,
    "candidatesTokenCount": 66,
    "totalTokenCount": 1659,
    "trafficType": "ON_DEMAND",
    "promptTokensDetails": [
      { "modality": "TEXT", "tokenCount": 1581 }
    ],
    "candidatesTokensDetails": [
      { "modality": "TEXT", "tokenCount": 66 }
    ],
    "thoughtsTokenCount": 12
  }
}
```

Notice that even the final text part carries a `thoughtSignature`. Because our harness persists that full `Content` object to SQLite, resuming the session later with `--session 8fd8be35` sends that signature back seamlessly on Turn 5.

---

## 5. The Transcript

Once you strip away the JSON envelope, the full conversation stored in SQLite is a clean alternating sequence of `user` and `model` messages. Running `bun run harness inspect 8fd8be35 --db /tmp/demo-app/harness.db` prints the complete transcript:

```text
=== Session 8fd8be35 ===
Title:    The test in cart.test.ts is failing. Inspect the files, fix the bug in cart.ts,
Model:    gemini-4-neon (global)
CWD:      /tmp/demo-app
Created:  2026-11-30T20:20:40.579Z
Updated:  2026-11-30T20:23:47.963Z
Stats:    4 API turn(s), 4 tool call(s), 5533 total tokens (193 thought tokens)

--- Transcript ---

[#1 role=user at=2026-11-30T20:20:40.580Z]
  [text]
    The test in cart.test.ts is failing. Inspect the files, fix the bug in cart.ts, and re-run bun test to verify.

[#2 role=model at=2026-11-30T20:21:08.835Z]
  [thought]
    **My Thought Process for Analyzing `cart.ts` and `cart.test.ts`** ...
  [functionCall read id=call_247711730198188211] (thoughtSignature: 372 chars)
    { "path": "cart.ts" }
  [functionCall read id=call_247711730198191182]
    { "path": "cart.test.ts" }

[#3 role=user at=2026-11-30T20:21:08.839Z]
  [functionResponse read id=call_247711730198188211]
    1: export interface CartItem {
    2:   name: string;
    3:   priceCents: number;
    4:   qty: number;
    5: }
    6:
    7: export function calculateTotalCents(items: CartItem[], discountPercent = 0): number {
    8:   const subtotal = items.reduce((sum, item) => sum + item.priceCents * item.qty, 0);
    9:   return Math.round(subtotal * (1 + discountPercent / 100));
    10: }
  [functionResponse read id=call_247711730198191182]
    1: import { expect, test } from "bun:test";
    2: import { calculateTotalCents } from "./cart.ts";
    3:
    4: test("applies percentage discount to cart subtotal", () => {
    5:   const items = [
    6:     { name: "Notebook", priceCents: 1200, qty: 2 },
    7:     { name: "Pen", priceCents: 300, qty: 2 },
    8:   ];
    9:   expect(calculateTotalCents(items, 10)).toBe(2700);
    10: });

[#4 role=model at=2026-11-30T20:22:01.019Z]
  [thought]
    **Oh, a bug in the cart calculation!** ...
  [functionCall edit id=call_14844529578920770620] (thoughtSignature: 576 chars)
    {
      "path": "cart.ts",
      "old_string": "  return Math.round(subtotal * (1 + discountPercent / 100));",
      "new_string": "  return Math.round(subtotal * (1 - discountPercent / 100));"
    }

[#5 role=user at=2026-11-30T20:22:01.020Z]
  [functionResponse edit id=call_14844529578920770620]
    Replaced 1 occurrence(s) in cart.ts.

[#6 role=model at=2026-11-30T20:23:44.060Z]
  [thought]
    **Verification Phase: Executing the Test Suite** ...
  [functionCall bash id=call_9845772684269811241] (thoughtSignature: 220 chars)
    { "command": "bun test" }

[#7 role=user at=2026-11-30T20:23:44.108Z]
  [functionResponse bash id=call_9845772684269811241]
    exit_code: 0
    stdout:
    bun test v1.4.2 (744846f84)
    stderr:

     1 pass
     0 fail
     1 expect() calls
    Ran 1 test across 1 file. [7.00ms]

[#8 role=model at=2026-11-30T20:23:47.963Z]
  [thought]
    **My Internal Monologue: A Concise Review and Synthesis** ...
  [text] (thoughtSignature: 256 chars)
    Fixed the discount calculation in `cart.ts` (line 9), changing `1 + discountPercent / 100` to `1 - discountPercent / 100` so discounts are subtracted from the subtotal rather than added.

    Verified with `bun test`: 1 pass, 0 fail.
```

Look at the alternating `role` structure (`#1 user`, `#2 model`, `#3 user`, `#4 model`, `#5 user`, `#6 model`, `#7 user`, `#8 model`). In the Gemini API, tool outputs are sent as `role: "user"` messages carrying `functionResponse` parts, not as a separate `"tool"` role.

---

## 6. Why a Simple SQLite Database Ties Everything Together

Most toy agent scripts keep `const contents = []` in memory. That works until the process exits, crashes, or you want to debug why turn 7 failed. Replacing that in memory array with a local SQLite database (`bun:sqlite`, zero external dependencies) fits in one small module (`src/db.ts`) and gives you persistence, resume, token accounting, and full raw trace auditing at once.

The schema has four tables:

```sql
CREATE TABLE sessions (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  model TEXT NOT NULL,
  location TEXT NOT NULL,
  cwd TEXT NOT NULL,
  system_prompt TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  role TEXT NOT NULL,
  content_json TEXT NOT NULL,   -- Exact Vertex Content JSON (keeps thoughtSignature intact)
  text_preview TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(session_id, seq)
);

CREATE TABLE tool_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  message_id INTEGER REFERENCES messages(id) ON DELETE CASCADE,
  call_id TEXT,
  name TEXT NOT NULL,
  args_json TEXT NOT NULL,
  output TEXT NOT NULL,
  is_error INTEGER NOT NULL DEFAULT 0,
  duration_ms INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE api_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  turn_index INTEGER NOT NULL,
  request_json TEXT NOT NULL,
  response_json TEXT NOT NULL,
  prompt_tokens INTEGER,
  candidates_tokens INTEGER,
  thoughts_tokens INTEGER,
  total_tokens INTEGER,
  latency_ms INTEGER NOT NULL,
  finish_reason TEXT,
  created_at TEXT NOT NULL
);
```

Here are the actual `api_turns` and `tool_calls` rows recorded in `/tmp/demo-app/harness.db` for session `8fd8be35`:

| `turn_index` | `prompt_tokens` | `thoughts_tokens` | `candidates_tokens` | `total_tokens` | `finish_reason` |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 854 | 41 | 39 | 934 | `STOP` |
| 2 | 1241 | 128 | 71 | 1440 | `STOP` |
| 3 | 1470 | 12 | 18 | 1500 | `STOP` |
| 4 | 1581 | 12 | 66 | 1659 | `STOP` |

| `id` | `name` | `args_json` | `is_error` | `duration_ms` |
| ---: | --- | --- | ---: | ---: |
| 1 | `read` | `{"path":"cart.ts"}` | 0 | 1 |
| 2 | `read` | `{"path":"cart.test.ts"}` | 0 | 0 |
| 3 | `edit` | `{"path":"cart.ts","old_string":"...","new_string":"..."}` | 0 | 1 |
| 4 | `bash` | `{"command":"bun test"}` | 0 | 48 |

Watch `prompt_tokens` grow monotonically across turns (`854 -> 1241 -> 1470 -> 1581`). Because the LLM is stateless, every turn resends the growing `messages` log. Seeing those numbers in SQLite makes the cost of verbose tool outputs obvious right away, which is why real harnesses truncate large outputs aggressively.

![Live Run Anatomy: 4 Turns and Monotonic Token Growth](./docs/images/turn-lifecycle.png)

And because `messages.content_json` stores the exact `Content` payload, resuming a finished session from a brand new process is a one line lookup:

```bash
bun run harness \
  --cwd /tmp/demo-app \
  --db /tmp/demo-app/harness.db \
  --session 8fd8be35 \
  -p "Add a second test for a 0% discount in cart.test.ts and run bun test."
```

`Agent.runUserMessage` loads `store.getContents("8fd8be35")`, appends the new user message as `#9`, and continues the conversation with every prior `thoughtSignature` intact.

---

## 7. The Core Loop in Code

Putting the pieces together, the entire core loop in `src/agent.ts` is straightforward to read top to bottom:

```ts
this.options.store.appendMessage(sessionId, {
  role: "user",
  parts: [{ text: userText }],
});

for (let step = 1; step <= this.maxSteps; step++) {
  const contents = this.options.store.getContents(sessionId);
  const result = await this.options.client.generate({
    model: session.model,
    systemInstruction: session.system_prompt,
    tools: [{ functionDeclarations: TOOL_DECLARATIONS }],
    contents,
    thinkingLevel: this.options.thinkingLevel,
  });

  this.options.store.recordApiTurn({ /* raw request, raw response, tokens, latency */ });
  const savedModelMessage = this.options.store.appendMessage(sessionId, result.candidateContent);

  const functionCallParts = (result.candidateContent.parts ?? []).filter((p) => p.functionCall);
  if (functionCallParts.length === 0) {
    return { /* final text + stats */ };
  }

  const responseParts: Part[] = [];
  for (const part of functionCallParts) {
    const { id, name = "", args = {} } = part.functionCall!;
    const toolResult = await executeTool(name, args as Record<string, unknown>, session.cwd);
    this.options.store.recordToolCall({ /* audit log */ });

    responseParts.push({
      functionResponse: {
        ...(id ? { id } : {}),
        name,
        response: toolResult.isError
          ? { error: toolResult.output }
          : { output: toolResult.output },
      },
    });
  }

  this.options.store.appendMessage(sessionId, { role: "user", parts: responseParts });
}
```

That is the whole harness. Everything else in the repo is tool edge cases, SQLite schema, and CLI presentation.

---

## 8. Run It Yourself

### Prerequisites

1. Install [Bun](https://bun.sh) (`>= 1.2`).
2. Authenticate with GCP Application Default Credentials and set your project:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
# Optional overrides (these are the defaults):
export GOOGLE_CLOUD_LOCATION="global"
export VERTEX_MODEL="gemini-4-neon"
```

### Commands

```bash
# Install dependencies and run the unit test suite (no GCP calls required)
bun install
bun test

# Inspect the exact system prompt and Vertex tool declarations
bun run harness show-prompt

# Run a single prompt (pass --trace to watch raw JSON live, --show-thoughts to print reasoning)
bun run harness -p "List the files in src/ and summarize how the loop terminates."

# Or start an interactive REPL
bun run harness

# List saved sessions in SQLite
bun run harness sessions

# Inspect the rendered transcript or the exact raw Vertex AI JSON for any session
bun run harness inspect <session_id>
bun run harness inspect <session_id> --raw

# Resume an existing session in a new process
bun run harness --session <session_id> -p "Now add a test for that edge case."
```

Pass `--confirm` if you want the CLI to prompt `[y/N]` before running `write`, `edit`, or `bash`.

---

## Where to Go Next

This repo stays intentionally small so you can read every line in one sitting. Once you understand the core loop, production harnesses layer on five extensions on top of the exact same foundation:

1. **Streaming (`generateContentStream`)**: Render text and thoughts token by token while accumulating the final `Content` parts (including `thoughtSignature`) to persist once the stream finishes.
2. **Context compaction**: When `promptTokenCount` approaches the model's context limit, summarize older tool outputs or older turns into a checkpoint message while keeping recent turns intact.
3. **Prompt caching**: Cache the stable prefix (`systemInstruction`, `tools`, and earlier turns) on Vertex AI to reduce latency and input token cost on long sessions.
4. **Sandboxing and permission rules**: Run `bash` inside a container or restricted sandbox, and replace `--confirm` with per command allowlists.
5. **Subagents**: Expose a fifth tool (`task`) that instantiates a child `Agent` with its own session row in SQLite and returns its final text summary as a `functionResponse`.
