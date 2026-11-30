import type { Content, Part, ThinkingLevel } from "@google/genai";
import type { SessionRecord, SessionStore } from "./db.ts";
import { buildSystemPrompt } from "./prompt.ts";
import { executeTool, TOOL_DECLARATIONS, type ToolResult } from "./tools.ts";
import type { GenerateResult, LlmClient } from "./vertex.ts";

export interface AgentOptions {
  store: SessionStore;
  client: LlmClient;
  model: string;
  location: string;
  cwd: string;
  thinkingLevel?: ThinkingLevel;
  maxSteps?: number;
}

export interface AgentCallbacks {
  onTurnStart?: (turnIndex: number, rawRequest: Record<string, unknown>) => void;
  onTurnEnd?: (turnIndex: number, result: GenerateResult) => void;
  onThought?: (thought: string) => void;
  onText?: (text: string) => void;
  onToolCall?: (call: { id?: string; name: string; args: Record<string, unknown> }) => void;
  onToolResult?: (call: { id?: string; name: string; result: ToolResult }) => void;
  approveTool?: (call: { name: string; args: Record<string, unknown> }) => Promise<boolean>;
}

export interface RunOutcome {
  sessionId: string;
  finalText: string;
  stepsUsed: number;
  toolCallsCount: number;
  totalTokens: number;
  hitMaxSteps: boolean;
}

/**
 * Minimal coding agent harness.
 *
 * One user prompt runs a loop:
 *   1. Append the user message to SQLite.
 *   2. Read full conversation history from SQLite and send it to Vertex AI.
 *   3. Persist the raw API turn and the model Content (including thoughtSignature).
 *   4. If the model emitted functionCall parts, run them locally, persist a
 *      user turn with functionResponse parts, and repeat.
 *   5. Otherwise, return the final text answer.
 */
export class Agent {
  private readonly maxSteps: number;

  constructor(private readonly options: AgentOptions) {
    this.maxSteps = options.maxSteps ?? 20;
  }

  startSession(title: string): SessionRecord {
    const cleanTitle = title.replace(/\s+/g, " ").trim().slice(0, 80) || "Untitled session";
    const systemPrompt = buildSystemPrompt({ cwd: this.options.cwd });
    return this.options.store.createSession({
      title: cleanTitle,
      model: this.options.model,
      location: this.options.location,
      cwd: this.options.cwd,
      systemPrompt,
    });
  }

  loadSession(sessionId: string): SessionRecord {
    const session = this.options.store.getSession(sessionId);
    if (!session) {
      throw new Error(`Session '${sessionId}' not found in SQLite database.`);
    }
    return session;
  }

  async runUserMessage(
    sessionId: string,
    userText: string,
    callbacks: AgentCallbacks = {}
  ): Promise<RunOutcome> {
    const session = this.loadSession(sessionId);

    this.options.store.appendMessage(sessionId, {
      role: "user",
      parts: [{ text: userText }],
    });

    let stepsUsed = 0;
    let toolCallsCount = 0;
    let totalTokens = 0;
    let lastAssistantText = "";

    for (let step = 1; step <= this.maxSteps; step++) {
      stepsUsed = step;
      const contents = this.options.store.getContents(sessionId);
      const turnIndex = this.options.store.getNextTurnIndex(sessionId);

      const requestPreview: Record<string, unknown> = {
        model: session.model,
        systemInstruction: { parts: [{ text: session.system_prompt }] },
        tools: [{ functionDeclarations: TOOL_DECLARATIONS }],
        contents,
        generationConfig: {
          thinkingConfig: {
            includeThoughts: true,
            ...(this.options.thinkingLevel ? { thinkingLevel: this.options.thinkingLevel } : {}),
          },
        },
      };
      callbacks.onTurnStart?.(turnIndex, requestPreview);

      const result = await this.options.client.generate({
        model: session.model,
        systemInstruction: session.system_prompt,
        tools: [{ functionDeclarations: TOOL_DECLARATIONS }],
        contents,
        thinkingLevel: this.options.thinkingLevel,
      });

      this.options.store.recordApiTurn({
        sessionId,
        turnIndex,
        request: result.rawRequest,
        response: result.rawResponse,
        promptTokens: result.usage.promptTokens,
        candidatesTokens: result.usage.candidatesTokens,
        thoughtsTokens: result.usage.thoughtsTokens,
        totalTokens: result.usage.totalTokens,
        latencyMs: result.latencyMs,
        finishReason: result.finishReason,
      });

      totalTokens += result.usage.totalTokens ?? 0;

      // Save the candidate Content verbatim so thoughtSignature survives across turns.
      const savedModelMessage = this.options.store.appendMessage(
        sessionId,
        result.candidateContent
      );

      callbacks.onTurnEnd?.(turnIndex, result);

      const parts = result.candidateContent.parts ?? [];
      const textChunks: string[] = [];
      const functionCallParts: Part[] = [];

      for (const part of parts) {
        if (part.thought && part.text) {
          callbacks.onThought?.(part.text);
        } else if (part.text) {
          textChunks.push(part.text);
          callbacks.onText?.(part.text);
        }
        if (part.functionCall) {
          functionCallParts.push(part);
        }
      }

      if (textChunks.length > 0) {
        lastAssistantText = textChunks.join("");
      }

      // Note: Vertex returns finishReason "STOP" even when calling tools, so we
      // terminate based on the absence of functionCall parts.
      if (functionCallParts.length === 0) {
        return {
          sessionId,
          finalText: lastAssistantText,
          stepsUsed,
          toolCallsCount,
          totalTokens,
          hitMaxSteps: false,
        };
      }

      const responseParts: Part[] = [];
      for (const part of functionCallParts) {
        const fc = part.functionCall!;
        const name = fc.name ?? "";
        const args = (fc.args ?? {}) as Record<string, unknown>;
        const id = fc.id;

        callbacks.onToolCall?.({ id, name, args });

        let toolResult: ToolResult;
        if (callbacks.approveTool && !(await callbacks.approveTool({ name, args }))) {
          toolResult = {
            output: "User declined to run this tool.",
            isError: true,
            durationMs: 0,
          };
        } else {
          toolResult = await executeTool(name, args, session.cwd);
        }

        toolCallsCount += 1;
        callbacks.onToolResult?.({ id, name, result: toolResult });

        const failedExit = toolResult.exitCode !== undefined && toolResult.exitCode !== 0;
        this.options.store.recordToolCall({
          sessionId,
          messageId: savedModelMessage.id,
          callId: id ?? null,
          name,
          args,
          output: toolResult.output,
          isError: toolResult.isError || failedExit,
          durationMs: toolResult.durationMs,
        });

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

      const toolResponseTurn: Content = {
        role: "user",
        parts: responseParts,
      };
      this.options.store.appendMessage(sessionId, toolResponseTurn);
    }

    return {
      sessionId,
      finalText: lastAssistantText || `Stopped after reaching maxSteps (${this.maxSteps}).`,
      stepsUsed,
      toolCallsCount,
      totalTokens,
      hitMaxSteps: true,
    };
  }
}
