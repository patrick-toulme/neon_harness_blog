import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Content } from "@google/genai";
import { SessionStore } from "../src/db.ts";

let dir: string;
let dbPath: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "harness-db-"));
  dbPath = join(dir, "test.db");
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

describe("SessionStore", () => {
  test("preserves thought and thoughtSignature verbatim across reopen", () => {
    const store1 = new SessionStore(dbPath);
    const session = store1.createSession({
      id: "sess0001",
      title: "Inspect thought signatures",
      model: "gemini-4-neon",
      location: "global",
      cwd: "/tmp/demo",
      systemPrompt: "System prompt text",
    });

    const modelContent: Content = {
      role: "model",
      parts: [
        { text: "Thinking through the edit...", thought: true },
        {
          functionCall: { id: "call_123", name: "read", args: { path: "app.ts" } },
          thoughtSignature: "BASE64_OPAQUE_SIGNATURE_PAYLOAD_==",
        },
      ],
    };

    store1.appendMessage(session.id, { role: "user", parts: [{ text: "Fix bug" }] });
    store1.appendMessage(session.id, modelContent);
    store1.close();

    // Reopen from disk to prove persistence survives process restarts.
    const store2 = new SessionStore(dbPath);
    const reloaded = store2.getContents("sess0001");
    expect(reloaded).toHaveLength(2);
    expect(reloaded[1]).toEqual(modelContent);
    expect(reloaded[1].parts?.[0].thought).toBe(true);
    expect(reloaded[1].parts?.[1].thoughtSignature).toBe("BASE64_OPAQUE_SIGNATURE_PAYLOAD_==");
    store2.close();
  });

  test("tracks tool calls, api turns, and session summary aggregates", () => {
    const store = new SessionStore(dbPath);
    const s = store.createSession({
      title: "Add helper",
      model: "gemini-4-neon",
      location: "global",
      cwd: "/tmp/demo",
      systemPrompt: "sys",
    });

    const msg = store.appendMessage(s.id, { role: "user", parts: [{ text: "Hello" }] });
    store.recordToolCall({
      sessionId: s.id,
      messageId: msg.id,
      callId: "call_1",
      name: "read",
      args: { path: "README.md" },
      output: "1: hello",
      isError: false,
      durationMs: 4,
    });
    store.recordApiTurn({
      sessionId: s.id,
      turnIndex: 1,
      request: { contents: [] },
      response: { candidates: [] },
      promptTokens: 100,
      candidatesTokens: 20,
      thoughtsTokens: 15,
      totalTokens: 135,
      latencyMs: 500,
      finishReason: "STOP",
    });

    const list = store.listSessions();
    expect(list).toHaveLength(1);
    expect(list[0].id).toBe(s.id);
    expect(list[0].message_count).toBe(1);
    expect(list[0].tool_call_count).toBe(1);
    expect(list[0].api_turn_count).toBe(1);
    expect(list[0].total_tokens).toBe(135);
    store.close();
  });
});
