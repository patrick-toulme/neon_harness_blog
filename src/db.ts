import { Database } from "bun:sqlite";
import { randomUUID } from "node:crypto";
import type { Content } from "@google/genai";

export interface SessionRecord {
  id: string;
  title: string;
  model: string;
  location: string;
  cwd: string;
  system_prompt: string;
  created_at: string;
  updated_at: string;
}

export interface SessionSummary extends SessionRecord {
  message_count: number;
  tool_call_count: number;
  api_turn_count: number;
  total_tokens: number;
}

export interface MessageRecord {
  id: number;
  session_id: string;
  seq: number;
  role: string;
  content_json: string;
  text_preview: string;
  created_at: string;
}

export interface ToolCallRecord {
  id: number;
  session_id: string;
  message_id: number | null;
  call_id: string | null;
  name: string;
  args_json: string;
  output: string;
  is_error: number;
  duration_ms: number;
  created_at: string;
}

export interface ApiTurnRecord {
  id: number;
  session_id: string;
  turn_index: number;
  request_json: string;
  response_json: string;
  prompt_tokens: number | null;
  candidates_tokens: number | null;
  thoughts_tokens: number | null;
  total_tokens: number | null;
  latency_ms: number;
  finish_reason: string | null;
  created_at: string;
}

export interface CreateSessionInput {
  id?: string;
  title: string;
  model: string;
  location: string;
  cwd: string;
  systemPrompt: string;
}

export interface RecordToolCallInput {
  sessionId: string;
  messageId?: number | null;
  callId?: string | null;
  name: string;
  args: Record<string, unknown>;
  output: string;
  isError: boolean;
  durationMs: number;
}

export interface RecordApiTurnInput {
  sessionId: string;
  turnIndex: number;
  request: Record<string, unknown>;
  response: Record<string, unknown>;
  promptTokens: number | null;
  candidatesTokens: number | null;
  thoughtsTokens: number | null;
  totalTokens: number | null;
  latencyMs: number;
  finishReason: string | null;
}

function summarizeContent(content: Content): string {
  const parts = content.parts ?? [];
  const snippets: string[] = [];
  for (const part of parts) {
    if (part.thought && part.text) {
      continue;
    }
    if (part.text) {
      snippets.push(part.text.replace(/\s+/g, " ").trim());
    } else if (part.functionCall) {
      snippets.push(`[call ${part.functionCall.name}]`);
    } else if (part.functionResponse) {
      snippets.push(`[result ${part.functionResponse.name}]`);
    }
  }
  const joined = snippets.join(" ").trim();
  return joined.length > 160 ? `${joined.slice(0, 157)}...` : joined;
}

/**
 * Append only SQLite store for agent sessions, verbatim Gemini Content turns,
 * tool executions, and raw Vertex API request/response snapshots.
 */
export class SessionStore {
  private readonly db: Database;

  constructor(dbPath: string = ".harness.db") {
    this.db = new Database(dbPath, { create: true });
    this.db.run("PRAGMA journal_mode = WAL;");
    this.db.run("PRAGMA foreign_keys = ON;");
    this.migrate();
  }

  private migrate(): void {
    this.db.run(`
      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        model TEXT NOT NULL,
        location TEXT NOT NULL,
        cwd TEXT NOT NULL,
        system_prompt TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        role TEXT NOT NULL,
        content_json TEXT NOT NULL,
        text_preview TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(session_id, seq)
      );

      CREATE TABLE IF NOT EXISTS tool_calls (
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

      CREATE TABLE IF NOT EXISTS api_turns (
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

      CREATE INDEX IF NOT EXISTS idx_messages_session_seq ON messages(session_id, seq);
      CREATE INDEX IF NOT EXISTS idx_tool_calls_session ON tool_calls(session_id);
      CREATE INDEX IF NOT EXISTS idx_api_turns_session ON api_turns(session_id, turn_index);
    `);
  }

  createSession(input: CreateSessionInput): SessionRecord {
    const id = input.id ?? randomUUID().slice(0, 8);
    const now = new Date().toISOString();
    this.db
      .query(
        `INSERT INTO sessions (id, title, model, location, cwd, system_prompt, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(id, input.title, input.model, input.location, input.cwd, input.systemPrompt, now, now);

    return {
      id,
      title: input.title,
      model: input.model,
      location: input.location,
      cwd: input.cwd,
      system_prompt: input.systemPrompt,
      created_at: now,
      updated_at: now,
    };
  }

  getSession(id: string): SessionRecord | null {
    return this.db.query<SessionRecord, [string]>("SELECT * FROM sessions WHERE id = ?").get(id);
  }

  listSessions(limit: number = 25): SessionSummary[] {
    return this.db
      .query<SessionSummary, [number]>(
        `SELECT
           s.*,
           (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count,
           (SELECT COUNT(*) FROM tool_calls t WHERE t.session_id = s.id) AS tool_call_count,
           (SELECT COUNT(*) FROM api_turns a WHERE a.session_id = s.id) AS api_turn_count,
           COALESCE((SELECT SUM(a.total_tokens) FROM api_turns a WHERE a.session_id = s.id), 0) AS total_tokens
         FROM sessions s
         ORDER BY s.updated_at DESC
         LIMIT ?`
      )
      .all(limit);
  }

  /**
   * Appends a Content turn verbatim as JSON so Vertex metadata such as
   * `thought` and `thoughtSignature` survives process restarts untouched.
   */
  appendMessage(sessionId: string, content: Content): MessageRecord {
    const role = content.role ?? "user";
    const contentJson = JSON.stringify(content);
    const preview = summarizeContent(content);
    const now = new Date().toISOString();

    const insertTx = this.db.transaction((): MessageRecord => {
      const row = this.db
        .query<{ next_seq: number }, [string]>(
          "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM messages WHERE session_id = ?"
        )
        .get(sessionId);
      const seq = row?.next_seq ?? 1;

      const info = this.db
        .query(
          `INSERT INTO messages (session_id, seq, role, content_json, text_preview, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
        .run(sessionId, seq, role, contentJson, preview, now);

      this.db.query("UPDATE sessions SET updated_at = ? WHERE id = ?").run(now, sessionId);

      return {
        id: Number(info.lastInsertRowid),
        session_id: sessionId,
        seq,
        role,
        content_json: contentJson,
        text_preview: preview,
        created_at: now,
      };
    });

    return insertTx();
  }

  getMessages(sessionId: string): MessageRecord[] {
    return this.db
      .query<MessageRecord, [string]>(
        "SELECT * FROM messages WHERE session_id = ? ORDER BY seq ASC"
      )
      .all(sessionId);
  }

  getContents(sessionId: string): Content[] {
    return this.getMessages(sessionId).map((row) => JSON.parse(row.content_json) as Content);
  }

  recordToolCall(input: RecordToolCallInput): number {
    const now = new Date().toISOString();
    const info = this.db
      .query(
        `INSERT INTO tool_calls
           (session_id, message_id, call_id, name, args_json, output, is_error, duration_ms, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        input.sessionId,
        input.messageId ?? null,
        input.callId ?? null,
        input.name,
        JSON.stringify(input.args),
        input.output,
        input.isError ? 1 : 0,
        input.durationMs,
        now
      );
    return Number(info.lastInsertRowid);
  }

  getToolCalls(sessionId: string): ToolCallRecord[] {
    return this.db
      .query<ToolCallRecord, [string]>(
        "SELECT * FROM tool_calls WHERE session_id = ? ORDER BY id ASC"
      )
      .all(sessionId);
  }

  getNextTurnIndex(sessionId: string): number {
    const row = this.db
      .query<{ next_turn: number }, [string]>(
        "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_turn FROM api_turns WHERE session_id = ?"
      )
      .get(sessionId);
    return row?.next_turn ?? 1;
  }

  recordApiTurn(input: RecordApiTurnInput): number {
    const now = new Date().toISOString();
    const info = this.db
      .query(
        `INSERT INTO api_turns
           (session_id, turn_index, request_json, response_json, prompt_tokens, candidates_tokens, thoughts_tokens, total_tokens, latency_ms, finish_reason, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        input.sessionId,
        input.turnIndex,
        JSON.stringify(input.request),
        JSON.stringify(input.response),
        input.promptTokens,
        input.candidatesTokens,
        input.thoughtsTokens,
        input.totalTokens,
        input.latencyMs,
        input.finishReason,
        now
      );
    return Number(info.lastInsertRowid);
  }

  getApiTurns(sessionId: string): ApiTurnRecord[] {
    return this.db
      .query<ApiTurnRecord, [string]>(
        "SELECT * FROM api_turns WHERE session_id = ? ORDER BY turn_index ASC"
      )
      .all(sessionId);
  }

  close(): void {
    this.db.close();
  }
}
