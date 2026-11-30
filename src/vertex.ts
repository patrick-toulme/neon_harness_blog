import { GoogleGenAI, ThinkingLevel, type Content, type Tool } from "@google/genai";

export const DEFAULT_MODEL = "gemini-4-neon";
export const DEFAULT_LOCATION = "global";
export const DEFAULT_THINKING_LEVEL = ThinkingLevel.LOW;

export interface VertexConfig {
  project: string;
  location: string;
  model: string;
  thinkingLevel: ThinkingLevel;
}

export interface VertexConfigOverrides {
  project?: string;
  location?: string;
  model?: string;
  thinkingLevel?: string;
}

export interface GenerateRequest {
  model: string;
  systemInstruction: string;
  tools: Tool[];
  contents: Content[];
  thinkingLevel?: ThinkingLevel;
}

export interface TokenUsage {
  promptTokens: number | null;
  candidatesTokens: number | null;
  thoughtsTokens: number | null;
  totalTokens: number | null;
}

export interface GenerateResult {
  rawRequest: Record<string, unknown>;
  rawResponse: Record<string, unknown>;
  candidateContent: Content;
  finishReason: string | null;
  usage: TokenUsage;
  latencyMs: number;
}

export interface LlmClient {
  generate(req: GenerateRequest): Promise<GenerateResult>;
}

export function parseThinkingLevel(value?: string): ThinkingLevel {
  if (!value) return DEFAULT_THINKING_LEVEL;
  const upper = value.trim().toUpperCase();
  switch (upper) {
    case "MINIMAL":
      return ThinkingLevel.MINIMAL;
    case "LOW":
      return ThinkingLevel.LOW;
    case "MEDIUM":
      return ThinkingLevel.MEDIUM;
    case "HIGH":
      return ThinkingLevel.HIGH;
    default:
      throw new Error(
        `Invalid thinking level '${value}'. Expected one of: MINIMAL, LOW, MEDIUM, HIGH.`
      );
  }
}

export function resolveVertexConfig(overrides: VertexConfigOverrides = {}): VertexConfig {
  const project =
    overrides.project ?? process.env.GOOGLE_CLOUD_PROJECT ?? process.env.GCLOUD_PROJECT ?? "";
  const location =
    overrides.location ??
    process.env.GOOGLE_CLOUD_LOCATION ??
    process.env.VERTEX_LOCATION ??
    DEFAULT_LOCATION;
  const model = overrides.model ?? process.env.VERTEX_MODEL ?? DEFAULT_MODEL;
  const thinkingLevel = parseThinkingLevel(
    overrides.thinkingLevel ?? process.env.VERTEX_THINKING_LEVEL
  );

  return { project, location, model, thinkingLevel };
}

/**
 * Strips SDK HTTP transport metadata (such as internal routing headers)
 * so only the Vertex AI JSON response body is persisted and displayed.
 */
export function stripSdkMetadata(response: unknown): Record<string, unknown> {
  const cloned = JSON.parse(JSON.stringify(response)) as Record<string, unknown>;
  delete cloned.sdkHttpResponse;
  return cloned;
}

/**
 * Thin Vertex AI client built on `@google/genai`.
 * Uses Application Default Credentials (gcloud auth application-default login).
 */
export class VertexGeminiClient implements LlmClient {
  private readonly ai: GoogleGenAI;

  constructor(private readonly config: Pick<VertexConfig, "project" | "location">) {
    if (!config.project) {
      throw new Error(
        "Missing GCP project ID. Set GOOGLE_CLOUD_PROJECT or pass --project <gcp-project-id>."
      );
    }

    this.ai = new GoogleGenAI({
      vertexai: true,
      project: config.project,
      location: config.location,
    });
  }

  async generate(req: GenerateRequest): Promise<GenerateResult> {
    const thinkingConfig = {
      includeThoughts: true,
      ...(req.thinkingLevel ? { thinkingLevel: req.thinkingLevel } : {}),
    };

    // Mirror the Vertex GenerateContent REST payload for trace logging.
    const rawRequest: Record<string, unknown> = {
      model: req.model,
      systemInstruction: {
        parts: [{ text: req.systemInstruction }],
      },
      tools: req.tools,
      contents: req.contents,
      generationConfig: {
        thinkingConfig,
      },
    };

    const started = performance.now();
    const response = await this.ai.models.generateContent({
      model: req.model,
      contents: req.contents,
      config: {
        systemInstruction: req.systemInstruction,
        tools: req.tools,
        thinkingConfig,
      },
    });
    const latencyMs = Math.round(performance.now() - started);

    const rawResponse = stripSdkMetadata(response);
    const candidate = response.candidates?.[0];
    if (!candidate?.content) {
      throw new Error(
        `Vertex AI returned no candidate content. Raw response: ${JSON.stringify(rawResponse)}`
      );
    }

    // Clone verbatim so thought and thoughtSignature fields remain intact.
    const candidateContent = JSON.parse(JSON.stringify(candidate.content)) as Content;
    if (!candidateContent.role) {
      candidateContent.role = "model";
    }

    const usageMeta = response.usageMetadata;
    return {
      rawRequest,
      rawResponse,
      candidateContent,
      finishReason: candidate.finishReason ?? null,
      usage: {
        promptTokens: usageMeta?.promptTokenCount ?? null,
        candidatesTokens: usageMeta?.candidatesTokenCount ?? null,
        thoughtsTokens: usageMeta?.thoughtsTokenCount ?? null,
        totalTokens: usageMeta?.totalTokenCount ?? null,
      },
      latencyMs,
    };
  }
}
