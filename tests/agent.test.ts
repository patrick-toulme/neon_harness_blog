import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Content } from "@google/genai";
import { Agent } from "../src/agent.ts";
import { SessionStore } from "../src/db.ts";
import { formatRawTurns, formatTranscript } from "../src/format.ts";
import type { GenerateRequest, GenerateResult, LlmClient } from "../src/vertex.ts";

class MockLlmClient implements LlmClient {
  public requests: GenerateRequest[] = [];
  private readonly responses: Content[];
  private idx = 0;

  constructor(responses: Content[]) {
    this.responses = responses;
  }

  async generate(req: GenerateRequest): Promise<GenerateResult> {
    // Snapshot the request contents at call time so later mutations cannot hide bugs.
    this.requests.push(JSON.parse(JSON.stringify(req)) as GenerateRequest);
    const content = this.responses[this.idx++];
    if (!content) {
      throw new Error(`MockLlmClient exhausted after ${this.idx - 1} calls.`);
    }

    return {
      rawRequest: {
        model: req.model,
        systemInstruction: { parts: [{ text: req.systemInstruction }] },
        tools: req.tools,
        contents: req.contents,
      },
      rawResponse: {
        candidates: [{ content, finishReason: "STOP" }],
        modelVersion: req.model,
        usageMetadata: {
          promptTokenCount: 100 * this.idx,
          candidatesTokenCount: 25,
          thoughtsTokenCount: 10,
          totalTokenCount: 100 * this.idx + 35,
        },
      },
      candidateContent: content,
      finishReason: "STOP",
      usage: {
        promptTokens: 100 * this.idx,
        candidatesTokens: 25,
        thoughtsTokens: 10,
        totalTokens: 100 * this.idx + 35,
      },
      latencyMs: 12,
    };
  }
}

let workspace: string;
let dbPath: string;

beforeEach(() => {
  workspace = mkdtempSync(join(tmpdir(), "harness-agent-"));
  dbPath = join(workspace, "harness.db");
});

afterEach(() => {
  rmSync(workspace, { recursive: true, force: true });
});

describe("Agent loop", () => {
  test("runs multi turn read -> edit -> bash loop and preserves thoughtSignature", async () => {
    writeFileSync(join(workspace, "math.ts"), "export const add = (a: number, b: number) => a - b;\n");

    const client = new MockLlmClient([
      {
        role: "model",
        parts: [
          { text: "First I will read math.ts.", thought: true },
          {
            functionCall: { id: "call_1", name: "read", args: { path: "math.ts" } },
            thoughtSignature: "SIG_TURN_1",
          },
        ],
      },
      {
        role: "model",
        parts: [
          { text: "It subtracts instead of adding. Fix it and verify.", thought: true },
          {
            functionCall: {
              id: "call_2",
              name: "edit",
              args: { path: "math.ts", old_string: "a - b", new_string: "a + b" },
            },
            thoughtSignature: "SIG_TURN_2",
          },
          {
            functionCall: {
              id: "call_3",
              name: "bash",
              args: { command: "bun -e 'import { add } from \"./math.ts\"; console.log(add(2, 3));'" },
            },
          },
        ],
      },
      {
        role: "model",
        parts: [
          { text: "Verified output is 5.", thought: true },
          { text: "Fixed add() in math.ts to return a + b and verified add(2, 3) === 5.", thoughtSignature: "SIG_TURN_3" },
        ],
      },
    ]);

    const store = new SessionStore(dbPath);
    const agent = new Agent({
      store,
      client,
      model: "gemini-4-neon",
      location: "global",
      cwd: workspace,
    });

    const session = agent.startSession("Fix add in math.ts");
    const outcome = await agent.runUserMessage(session.id, "Fix add in math.ts");

    expect(outcome.hitMaxSteps).toBe(false);
    expect(outcome.stepsUsed).toBe(3);
    expect(outcome.toolCallsCount).toBe(3);
    expect(outcome.finalText).toContain("add(2, 3) === 5");
    expect(readFileSync(join(workspace, "math.ts"), "utf8")).toContain("a + b");

    // Verify Turn 2 received Turn 1's thoughtSignature and matching functionResponse id.
    expect(client.requests).toHaveLength(3);
    const turn2Contents = client.requests[1].contents;
    expect(turn2Contents).toHaveLength(3);
    expect(turn2Contents[1].parts?.[1].thoughtSignature).toBe("SIG_TURN_1");
    expect(turn2Contents[2].parts?.[0].functionResponse?.id).toBe("call_1");
    expect(turn2Contents[2].parts?.[0].functionResponse?.name).toBe("read");

    // Verify Turn 3 received parallel tool results in order.
    const turn3ToolResponses = client.requests[2].contents[4].parts ?? [];
    expect(turn3ToolResponses).toHaveLength(2);
    expect(turn3ToolResponses[0].functionResponse?.id).toBe("call_2");
    expect(turn3ToolResponses[1].functionResponse?.id).toBe("call_3");
    expect(String(turn3ToolResponses[1].functionResponse?.response?.output)).toContain("5");

    // Verify transcript and raw formatting render cleanly.
    const transcript = formatTranscript(
      session,
      store.getMessages(session.id),
      store.getToolCalls(session.id),
      store.getApiTurns(session.id)
    );
    expect(transcript).toContain("[functionCall read id=call_1]");
    expect(transcript).toContain("thoughtSignature");

    const rawDump = formatRawTurns(store.getApiTurns(session.id));
    expect(rawDump).toContain("RAW REQUEST JSON");
    expect(rawDump).toContain("RAW RESPONSE JSON");
    expect(rawDump).toContain("SIG_TURN_1");

    store.close();
  });

  test("resumes an existing session across separate Agent and SessionStore instances", async () => {
    const store1 = new SessionStore(dbPath);
    const client1 = new MockLlmClient([
      { role: "model", parts: [{ text: "Remembered alpha.", thoughtSignature: "SIG_PREV" }] },
    ]);
    const agent1 = new Agent({
      store: store1,
      client: client1,
      model: "gemini-4-neon",
      location: "global",
      cwd: workspace,
    });
    const session = agent1.startSession("Resume test");
    await agent1.runUserMessage(session.id, "Remember alpha");
    store1.close();

    // New process simulation: reopen SQLite and resume session.
    const store2 = new SessionStore(dbPath);
    const client2 = new MockLlmClient([{ role: "model", parts: [{ text: "You said alpha." }] }]);
    const agent2 = new Agent({
      store: store2,
      client: client2,
      model: "gemini-4-neon",
      location: "global",
      cwd: workspace,
    });
    const outcome2 = await agent2.runUserMessage(session.id, "What did I say?");
    expect(outcome2.finalText).toBe("You said alpha.");

    // Turn 2's history includes turn 1 user + turn 1 model (with signature) + turn 2 user.
    const sent = client2.requests[0].contents;
    expect(sent).toHaveLength(3);
    expect(sent[1].parts?.[0].thoughtSignature).toBe("SIG_PREV");
    expect(sent[2].parts?.[0].text).toBe("What did I say?");
    store2.close();
  });

  test("sends error functionResponse when approveTool declines execution", async () => {
    const store = new SessionStore(dbPath);
    const client = new MockLlmClient([
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_deny", name: "bash", args: { command: "touch should_not_exist" } } },
        ],
      },
      { role: "model", parts: [{ text: "Understood, I skipped the command." }] },
    ]);
    const agent = new Agent({
      store,
      client,
      model: "gemini-4-neon",
      location: "global",
      cwd: workspace,
    });
    const session = agent.startSession("Approval test");
    const outcome = await agent.runUserMessage(session.id, "Run a command", {
      approveTool: async () => false,
    });

    expect(outcome.finalText).toContain("skipped");
    const responsePart = client.requests[1].contents[2].parts?.[0].functionResponse;
    expect(responsePart?.response).toEqual({ error: "User declined to run this tool." });
    store.close();
  });
});
