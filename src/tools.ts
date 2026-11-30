import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import type { FunctionDeclaration } from "@google/genai";

export const DEFAULT_READ_LIMIT = 200;
export const MAX_READ_LIMIT = 1000;
export const MAX_LINE_CHARS = 2000;
export const DEFAULT_BASH_TIMEOUT_MS = 30_000;
export const MAX_BASH_TIMEOUT_MS = 120_000;
export const MAX_BASH_OUTPUT_CHARS = 16_000;

export interface ToolResult {
  output: string;
  isError: boolean;
  durationMs: number;
  /** Non zero exit code for bash commands that ran to completion. */
  exitCode?: number;
}

/**
 * Tool declarations sent to Vertex AI in the `tools` array.
 * Gemini reads these names, descriptions, and JSON schemas to decide when
 * and how to emit a `functionCall` part.
 */
export const TOOL_DECLARATIONS: FunctionDeclaration[] = [
  {
    name: "read",
    description:
      "Read a text file with 1 indexed line numbers, or list entries when the path is a directory.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        path: {
          type: "string",
          description: "File or directory path, relative to the working directory or absolute.",
        },
        offset: {
          type: "integer",
          description: "1 indexed starting line number (default: 1).",
        },
        limit: {
          type: "integer",
          description: `Maximum number of lines to return (default: ${DEFAULT_READ_LIMIT}, max: ${MAX_READ_LIMIT}).`,
        },
      },
      required: ["path"],
    },
  },
  {
    name: "write",
    description:
      "Create a new file or overwrite an existing file with the provided UTF-8 text content. Creates parent directories automatically.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        path: {
          type: "string",
          description: "Target file path, relative to the working directory or absolute.",
        },
        content: {
          type: "string",
          description: "Complete text content to write to the file.",
        },
      },
      required: ["path", "content"],
    },
  },
  {
    name: "edit",
    description:
      "Replace an exact substring in an existing file. Fails if old_string is not found or matches multiple locations unless replace_all is true.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        path: {
          type: "string",
          description: "Path to the existing file to modify.",
        },
        old_string: {
          type: "string",
          description: "Exact text to locate in the file (must not include line number prefixes).",
        },
        new_string: {
          type: "string",
          description: "Replacement text (must differ from old_string).",
        },
        replace_all: {
          type: "boolean",
          description: "Replace every occurrence of old_string instead of requiring a unique match (default: false).",
        },
      },
      required: ["path", "old_string", "new_string"],
    },
  },
  {
    name: "bash",
    description:
      "Run a shell command with bash in the workspace working directory and return exit_code, stdout, and stderr.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        command: {
          type: "string",
          description: "The bash command to execute.",
        },
        timeout_ms: {
          type: "integer",
          description: `Execution timeout in milliseconds (default: ${DEFAULT_BASH_TIMEOUT_MS}, max: ${MAX_BASH_TIMEOUT_MS}).`,
        },
      },
      required: ["command"],
    },
  },
];

function truncateMiddle(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const half = Math.floor(maxChars / 2);
  const omitted = text.length - maxChars;
  return `${text.slice(0, half)}\n... [${omitted} chars omitted] ...\n${text.slice(-half)}`;
}

function runRead(args: Record<string, unknown>, cwd: string): { output: string; isError: boolean } {
  const inputPath = args.path;
  if (typeof inputPath !== "string" || inputPath.trim().length === 0) {
    return { output: "Invalid argument: 'path' must be a non empty string.", isError: true };
  }

  const target = resolve(cwd, inputPath);
  let stats;
  try {
    stats = statSync(target);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { output: `Failed to stat '${inputPath}': ${message}`, isError: true };
  }

  if (stats.isDirectory()) {
    const entries = readdirSync(target, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((entry) => (entry.isDirectory() ? `${entry.name}/` : entry.name));
    if (entries.length === 0) {
      return { output: `(empty directory: ${inputPath})`, isError: false };
    }
    return { output: entries.join("\n"), isError: false };
  }

  const rawOffset = typeof args.offset === "number" && Number.isFinite(args.offset) ? Math.floor(args.offset) : 1;
  const rawLimit =
    typeof args.limit === "number" && Number.isFinite(args.limit) ? Math.floor(args.limit) : DEFAULT_READ_LIMIT;
  const offset = Math.max(1, rawOffset);
  const limit = Math.min(MAX_READ_LIMIT, Math.max(1, rawLimit));

  let content: string;
  try {
    content = readFileSync(target, "utf8");
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { output: `Failed to read '${inputPath}': ${message}`, isError: true };
  }

  if (content.length === 0) {
    return { output: `(empty file: ${inputPath})`, isError: false };
  }

  const allLines = content.split("\n");
  const startIdx = offset - 1;
  if (startIdx >= allLines.length) {
    return {
      output: `Requested offset ${offset} is past end of file (${allLines.length} lines).`,
      isError: true,
    };
  }

  const endIdx = Math.min(allLines.length, startIdx + limit);
  const formatted = allLines.slice(startIdx, endIdx).map((line, i) => {
    const lineNum = startIdx + i + 1;
    const clipped =
      line.length > MAX_LINE_CHARS ? `${line.slice(0, MAX_LINE_CHARS)}... [line truncated]` : line;
    return `${lineNum}: ${clipped}`;
  });

  if (endIdx < allLines.length) {
    formatted.push(
      `... (showing lines ${offset} to ${endIdx} of ${allLines.length}; pass offset=${endIdx + 1} to continue)`
    );
  }

  return { output: formatted.join("\n"), isError: false };
}

function runWrite(args: Record<string, unknown>, cwd: string): { output: string; isError: boolean } {
  const inputPath = args.path;
  const content = args.content;

  if (typeof inputPath !== "string" || inputPath.trim().length === 0) {
    return { output: "Invalid argument: 'path' must be a non empty string.", isError: true };
  }
  if (typeof content !== "string") {
    return { output: "Invalid argument: 'content' must be a string.", isError: true };
  }

  const target = resolve(cwd, inputPath);
  try {
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, content, "utf8");
    const byteCount = Buffer.byteLength(content, "utf8");
    const lineCount = content.length === 0 ? 0 : content.split("\n").length;
    return {
      output: `Wrote ${byteCount} bytes (${lineCount} lines) to ${inputPath}.`,
      isError: false,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { output: `Failed to write '${inputPath}': ${message}`, isError: true };
  }
}

function runEdit(args: Record<string, unknown>, cwd: string): { output: string; isError: boolean } {
  const inputPath = args.path;
  const oldString = args.old_string;
  const newString = args.new_string;
  const replaceAll = args.replace_all === true;

  if (typeof inputPath !== "string" || inputPath.trim().length === 0) {
    return { output: "Invalid argument: 'path' must be a non empty string.", isError: true };
  }
  if (typeof oldString !== "string" || oldString.length === 0) {
    return { output: "Invalid argument: 'old_string' must be a non empty string.", isError: true };
  }
  if (typeof newString !== "string") {
    return { output: "Invalid argument: 'new_string' must be a string.", isError: true };
  }
  if (oldString === newString) {
    return { output: "Invalid argument: 'new_string' must differ from 'old_string'.", isError: true };
  }

  const target = resolve(cwd, inputPath);
  let original: string;
  try {
    original = readFileSync(target, "utf8");
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { output: `Failed to read '${inputPath}': ${message}`, isError: true };
  }

  const parts = original.split(oldString);
  const occurrences = parts.length - 1;
  if (occurrences === 0) {
    return { output: `old_string not found in '${inputPath}'.`, isError: true };
  }
  if (occurrences > 1 && !replaceAll) {
    return {
      output: `old_string matched ${occurrences} times in '${inputPath}'. Provide more surrounding context or pass replace_all=true.`,
      isError: true,
    };
  }

  // Avoid String.prototype.replace because replacement strings interpret $& and $1 tokens.
  let updated: string;
  let replacedCount: number;
  if (replaceAll) {
    updated = parts.join(newString);
    replacedCount = occurrences;
  } else {
    const idx = original.indexOf(oldString);
    updated = original.slice(0, idx) + newString + original.slice(idx + oldString.length);
    replacedCount = 1;
  }

  try {
    writeFileSync(target, updated, "utf8");
    return {
      output: `Replaced ${replacedCount} occurrence(s) in ${inputPath}.`,
      isError: false,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { output: `Failed to write '${inputPath}': ${message}`, isError: true };
  }
}

async function runBash(
  args: Record<string, unknown>,
  cwd: string
): Promise<{ output: string; isError: boolean; exitCode?: number }> {
  const command = args.command;
  if (typeof command !== "string" || command.trim().length === 0) {
    return { output: "Invalid argument: 'command' must be a non empty string.", isError: true };
  }

  const rawTimeout =
    typeof args.timeout_ms === "number" && Number.isFinite(args.timeout_ms)
      ? Math.floor(args.timeout_ms)
      : DEFAULT_BASH_TIMEOUT_MS;
  const timeoutMs = Math.min(MAX_BASH_TIMEOUT_MS, Math.max(100, rawTimeout));

  const proc = Bun.spawn(["bash", "-c", command], {
    cwd,
    stdout: "pipe",
    stderr: "pipe",
  });

  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    try {
      proc.kill("SIGKILL");
    } catch {
      // Process already exited.
    }
  }, timeoutMs);

  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);

    const cleanStdout = truncateMiddle(stdout.trimEnd(), MAX_BASH_OUTPUT_CHARS);
    const cleanStderr = truncateMiddle(stderr.trimEnd(), MAX_BASH_OUTPUT_CHARS);

    const sections: string[] = [];
    if (timedOut) {
      sections.push(`Command timed out after ${timeoutMs}ms.`);
    } else {
      sections.push(`exit_code: ${exitCode}`);
    }
    if (cleanStdout.length > 0) {
      sections.push(`stdout:\n${cleanStdout}`);
    }
    if (cleanStderr.length > 0) {
      sections.push(`stderr:\n${cleanStderr}`);
    }
    if (cleanStdout.length === 0 && cleanStderr.length === 0) {
      sections.push("(no output)");
    }

    return {
      output: sections.join("\n"),
      isError: timedOut,
      exitCode: timedOut ? undefined : exitCode,
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function executeTool(
  name: string,
  args: Record<string, unknown>,
  cwd: string
): Promise<ToolResult> {
  const started = performance.now();
  let result: { output: string; isError: boolean; exitCode?: number };

  switch (name) {
    case "read":
      result = runRead(args, cwd);
      break;
    case "write":
      result = runWrite(args, cwd);
      break;
    case "edit":
      result = runEdit(args, cwd);
      break;
    case "bash":
      result = await runBash(args, cwd);
      break;
    default:
      result = { output: `Unknown tool '${name}'.`, isError: true };
  }

  return {
    output: result.output,
    isError: result.isError,
    exitCode: result.exitCode,
    durationMs: Math.round(performance.now() - started),
  };
}
