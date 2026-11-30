import type { Content } from "@google/genai";
import type {
  ApiTurnRecord,
  MessageRecord,
  SessionRecord,
  SessionSummary,
  ToolCallRecord,
} from "./db.ts";

export function formatSessionList(sessions: SessionSummary[]): string {
  if (sessions.length === 0) {
    return "No sessions found.";
  }

  const header = [
    "ID".padEnd(10),
    "MODEL".padEnd(16),
    "TURNS".padStart(5),
    "TOOLS".padStart(5),
    "TOKENS".padStart(8),
    "UPDATED".padEnd(20),
    "TITLE",
  ].join("  ");

  const divider = "-".repeat(header.length + 12);
  const rows = sessions.map((s) =>
    [
      s.id.padEnd(10),
      s.model.slice(0, 16).padEnd(16),
      String(s.api_turn_count).padStart(5),
      String(s.tool_call_count).padStart(5),
      String(s.total_tokens).padStart(8),
      s.updated_at.slice(0, 19).replace("T", " ").padEnd(20),
      s.title,
    ].join("  ")
  );

  return [header, divider, ...rows].join("\n");
}

function indent(text: string, prefix: string = "  "): string {
  return text
    .split("\n")
    .map((line) => `${prefix}${line}`)
    .join("\n");
}

export function formatTranscript(
  session: SessionRecord,
  messages: MessageRecord[],
  toolCalls: ToolCallRecord[],
  apiTurns: ApiTurnRecord[]
): string {
  const lines: string[] = [];

  lines.push(`=== Session ${session.id} ===`);
  lines.push(`Title:    ${session.title}`);
  lines.push(`Model:    ${session.model} (${session.location})`);
  lines.push(`CWD:      ${session.cwd}`);
  lines.push(`Created:  ${session.created_at}`);
  lines.push(`Updated:  ${session.updated_at}`);

  const totalTokens = apiTurns.reduce((sum, t) => sum + (t.total_tokens ?? 0), 0);
  const totalThoughts = apiTurns.reduce((sum, t) => sum + (t.thoughts_tokens ?? 0), 0);
  lines.push(
    `Stats:    ${apiTurns.length} API turn(s), ${toolCalls.length} tool call(s), ${totalTokens} total tokens (${totalThoughts} thought tokens)`
  );

  lines.push("");
  lines.push("--- System Prompt ---");
  lines.push(session.system_prompt);
  lines.push("");
  lines.push("--- Transcript ---");

  for (const row of messages) {
    const content = JSON.parse(row.content_json) as Content;
    const parts = content.parts ?? [];
    lines.push("");
    lines.push(`[#${row.seq} role=${row.role} at=${row.created_at}]`);

    for (const part of parts) {
      if (part.thought && part.text) {
        lines.push("  [thought]");
        lines.push(indent(part.text.trim(), "    "));
      } else if (part.text) {
        const sigNote = part.thoughtSignature
          ? ` (thoughtSignature: ${part.thoughtSignature.length} chars)`
          : "";
        lines.push(`  [text]${sigNote}`);
        lines.push(indent(part.text.trimEnd(), "    "));
      } else if (part.functionCall) {
        const fc = part.functionCall;
        const sigNote = part.thoughtSignature
          ? ` (thoughtSignature: ${part.thoughtSignature.length} chars)`
          : "";
        const idNote = fc.id ? ` id=${fc.id}` : "";
        lines.push(`  [functionCall ${fc.name}${idNote}]${sigNote}`);
        lines.push(indent(JSON.stringify(fc.args ?? {}, null, 2), "    "));
      } else if (part.functionResponse) {
        const fr = part.functionResponse;
        const idNote = fr.id ? ` id=${fr.id}` : "";
        lines.push(`  [functionResponse ${fr.name}${idNote}]`);
        const payload = fr.response ?? {};
        const body =
          typeof payload.error === "string"
            ? `ERROR: ${payload.error}`
            : typeof payload.output === "string"
              ? payload.output
              : JSON.stringify(payload, null, 2);
        lines.push(indent(body, "    "));
      }
    }
  }

  return lines.join("\n");
}

export function formatRawTurns(apiTurns: ApiTurnRecord[]): string {
  if (apiTurns.length === 0) {
    return "No API turns recorded for this session.";
  }

  const blocks: string[] = [];
  for (const turn of apiTurns) {
    const reqObj = JSON.parse(turn.request_json);
    const respObj = JSON.parse(turn.response_json);

    blocks.push(
      [
        `================ API Turn ${turn.turn_index} ================`,
        `Latency: ${turn.latency_ms}ms | Finish: ${turn.finish_reason ?? "n/a"} | Tokens: prompt=${turn.prompt_tokens ?? "?"} thoughts=${turn.thoughts_tokens ?? "?"} output=${turn.candidates_tokens ?? "?"} total=${turn.total_tokens ?? "?"}`,
        "",
        "--- RAW REQUEST JSON ---",
        JSON.stringify(reqObj, null, 2),
        "",
        "--- RAW RESPONSE JSON ---",
        JSON.stringify(respObj, null, 2),
      ].join("\n")
    );
  }

  return blocks.join("\n\n");
}
