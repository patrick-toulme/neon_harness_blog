import { resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { parseArgs } from "node:util";
import { Agent } from "./agent.ts";
import { SessionStore } from "./db.ts";
import { formatRawTurns, formatSessionList, formatTranscript } from "./format.ts";
import { buildSystemPrompt } from "./prompt.ts";
import { TOOL_DECLARATIONS } from "./tools.ts";
import {
  DEFAULT_LOCATION,
  DEFAULT_MODEL,
  DEFAULT_THINKING_LEVEL,
  resolveVertexConfig,
  VertexGeminiClient,
} from "./vertex.ts";

const HELP_TEXT = `simple-gemini-harness: minimal coding agent harness for Gemini Neon on Vertex AI

Usage:
  bun run harness [options]                       Start interactive REPL
  bun run harness -p "<prompt>" [options]         Run a single prompt
  bun run harness sessions [--db <path>]          List saved SQLite sessions
  bun run harness inspect <id> [--raw]            Inspect session transcript or raw API JSON
  bun run harness show-prompt [--cwd <dir>]       Print system prompt and tool schemas

Options:
  -p, --prompt <text>      Run one prompt and exit
  -s, --session <id>       Resume an existing session from SQLite
      --db <path>          SQLite database path (default: .harness.db or $HARNESS_DB)
      --cwd <dir>          Workspace directory for tools (default: current directory)
      --model <id>         Vertex AI model ID (default: ${DEFAULT_MODEL} or $VERTEX_MODEL)
      --location <loc>     Vertex AI location (default: ${DEFAULT_LOCATION} or $GOOGLE_CLOUD_LOCATION)
      --project <id>       GCP project ID (default: $GOOGLE_CLOUD_PROJECT)
      --thinking <level>   MINIMAL | LOW | MEDIUM | HIGH (default: ${DEFAULT_THINKING_LEVEL})
      --max-steps <n>      Max tool iterations per prompt (default: 20)
      --show-thoughts      Print model thinking blocks to stderr
      --trace              Print raw JSON requests and responses to stderr as they happen
      --confirm            Prompt before running write, edit, or bash tools
      --raw                With 'inspect', print raw Vertex AI request and response JSON
  -h, --help               Show this help message
`;

function formatArgsPreview(args: Record<string, unknown>): string {
  const json = JSON.stringify(args);
  return json.length > 140 ? `${json.slice(0, 137)}...` : json;
}

function printOutputPreview(output: string): string {
  const lines = output.split("\n");
  if (lines.length <= 6 && output.length <= 400) {
    return output;
  }
  const head = lines.slice(0, 5).join("\n").slice(0, 350);
  return `${head}\n... (${lines.length} lines, ${output.length} chars total)`;
}

async function main(): Promise<void> {
  const { values, positionals } = parseArgs({
    args: Bun.argv.slice(2),
    allowPositionals: true,
    options: {
      prompt: { type: "string", short: "p" },
      session: { type: "string", short: "s" },
      db: { type: "string" },
      cwd: { type: "string" },
      model: { type: "string" },
      location: { type: "string" },
      project: { type: "string" },
      thinking: { type: "string" },
      "max-steps": { type: "string" },
      "show-thoughts": { type: "boolean", default: false },
      trace: { type: "boolean", default: false },
      confirm: { type: "boolean", default: false },
      raw: { type: "boolean", default: false },
      help: { type: "boolean", short: "h", default: false },
    },
  });

  if (values.help) {
    console.log(HELP_TEXT);
    return;
  }

  const cwd = resolve(values.cwd ?? process.cwd());
  const dbPath = resolve(values.db ?? process.env.HARNESS_DB ?? ".harness.db");
  const subcommand = positionals[0];

  if (subcommand === "show-prompt") {
    console.log("=== System Prompt ===\n");
    console.log(buildSystemPrompt({ cwd }));
    console.log("\n=== Tool Declarations (Vertex AI JSON) ===\n");
    console.log(JSON.stringify({ functionDeclarations: TOOL_DECLARATIONS }, null, 2));
    return;
  }

  const store = new SessionStore(dbPath);
  try {
    if (subcommand === "sessions") {
      console.log(formatSessionList(store.listSessions()));
      return;
    }

    if (subcommand === "inspect") {
      const targetId = positionals[1];
      if (!targetId) {
        console.error("Usage: bun run harness inspect <session_id> [--raw]");
        process.exitCode = 1;
        return;
      }
      const session = store.getSession(targetId);
      if (!session) {
        console.error(`Session '${targetId}' not found in ${dbPath}.`);
        process.exitCode = 1;
        return;
      }
      const apiTurns = store.getApiTurns(targetId);
      if (values.raw) {
        console.log(formatRawTurns(apiTurns));
      } else {
        const messages = store.getMessages(targetId);
        const toolCalls = store.getToolCalls(targetId);
        console.log(formatTranscript(session, messages, toolCalls, apiTurns));
      }
      return;
    }

    const vertexConfig = resolveVertexConfig({
      project: values.project,
      location: values.location,
      model: values.model,
      thinkingLevel: values.thinking,
    });

    const maxSteps = values["max-steps"] ? Number.parseInt(values["max-steps"], 10) : 20;
    if (!Number.isFinite(maxSteps) || maxSteps < 1) {
      throw new Error("--max-steps must be a positive integer.");
    }

    const client = new VertexGeminiClient({
      project: vertexConfig.project,
      location: vertexConfig.location,
    });

    const agent = new Agent({
      store,
      client,
      model: vertexConfig.model,
      location: vertexConfig.location,
      cwd,
      thinkingLevel: vertexConfig.thinkingLevel,
      maxSteps,
    });

    let rl: ReturnType<typeof createInterface> | null = null;
    const ensureReadline = () => {
      if (!rl) {
        rl = createInterface({ input: process.stdin, output: process.stderr });
      }
      return rl;
    };
    const closeReadline = () => {
      if (rl) {
        rl.close();
        rl = null;
      }
    };

    const makeCallbacks = () => ({
      onTurnStart: (turnIndex: number, rawRequest: Record<string, unknown>) => {
        if (values.trace) {
          console.error(`\n[trace] >>> API Turn ${turnIndex} Request`);
          console.error(JSON.stringify(rawRequest, null, 2));
        }
      },
      onTurnEnd: (turnIndex: number, result: { rawResponse: Record<string, unknown>; latencyMs: number; usage: { totalTokens: number | null } }) => {
        if (values.trace) {
          console.error(
            `\n[trace] <<< API Turn ${turnIndex} Response (${result.latencyMs}ms, ${result.usage.totalTokens ?? "?"} tokens)`
          );
          console.error(JSON.stringify(result.rawResponse, null, 2));
        }
      },
      onThought: (thought: string) => {
        if (values["show-thoughts"]) {
          console.error(`\n[thought]\n${thought.trim()}\n`);
        }
      },
      onToolCall: ({ name, args }: { name: string; args: Record<string, unknown> }) => {
        console.error(`[tool] ${name} ${formatArgsPreview(args)}`);
      },
      onToolResult: ({
        name,
        result,
      }: {
        name: string;
        result: { output: string; isError: boolean; durationMs: number };
      }) => {
        const status = result.isError ? "error" : "ok";
        console.error(`[tool] ${name} -> ${status} (${result.durationMs}ms)`);
        if (values.trace) {
          console.error(printOutputPreview(result.output));
        }
      },
      approveTool: values.confirm
        ? async ({ name, args }: { name: string; args: Record<string, unknown> }) => {
            if (name === "read") return true;
            const iface = ensureReadline();
            const answer = await iface.question(
              `Approve ${name}(${formatArgsPreview(args)})? [y/N] `
            );
            return answer.trim().toLowerCase() === "y";
          }
        : undefined,
    });

    // One shot mode: -p "..."
    if (values.prompt) {
      const session = values.session
        ? agent.loadSession(values.session)
        : agent.startSession(values.prompt);

      console.error(
        `[session ${session.id}] model=${session.model} location=${session.location} db=${dbPath}`
      );
      const outcome = await agent.runUserMessage(session.id, values.prompt, makeCallbacks());
      console.log(outcome.finalText);
      console.error(
        `\n[done] session=${outcome.sessionId} steps=${outcome.stepsUsed} tools=${outcome.toolCallsCount} tokens=${outcome.totalTokens}`
      );
      closeReadline();
      return;
    }

    // Interactive REPL mode
    const iface = ensureReadline();
    let session = values.session ? agent.loadSession(values.session) : null;

    console.error(
      `simple-gemini-harness (model=${vertexConfig.model}, location=${vertexConfig.location}, db=${dbPath})`
    );
    if (session) {
      console.error(`Resumed session ${session.id}: ${session.title}`);
    } else {
      console.error("Commands: /history, /raw, /session, /quit");
    }

    try {
      while (true) {
        const line = (await iface.question("\nyou> ")).trim();
        if (!line) continue;
        if (line === "/quit" || line === "/exit") break;

        if (line === "/session") {
          console.error(session ? `Current session: ${session.id}` : "No active session yet.");
          continue;
        }
        if (line === "/history") {
          if (!session) {
            console.error("No active session yet.");
          } else {
            console.log(
              formatTranscript(
                session,
                store.getMessages(session.id),
                store.getToolCalls(session.id),
                store.getApiTurns(session.id)
              )
            );
          }
          continue;
        }
        if (line === "/raw") {
          if (!session) {
            console.error("No active session yet.");
          } else {
            console.log(formatRawTurns(store.getApiTurns(session.id)));
          }
          continue;
        }

        if (!session) {
          session = agent.startSession(line);
          console.error(`[started session ${session.id}]`);
        }

        const outcome = await agent.runUserMessage(session.id, line, makeCallbacks());
        console.log(`\nassistant>\n${outcome.finalText}`);
        console.error(
          `[turn stats: steps=${outcome.stepsUsed} tools=${outcome.toolCallsCount} tokens=${outcome.totalTokens}]`
        );
      }
    } finally {
      iface.close();
    }
  } finally {
    store.close();
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
