import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ThinkingLevel } from "@google/genai";
import { detectGcpProject, resolveVertexConfig } from "../src/vertex.ts";

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "harness-vertex-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

describe("Vertex config and project detection", () => {
  test("prefers explicit flag over env, ADC quota_project_id, and gcloud", () => {
    const adcFile = join(dir, "adc.json");
    writeFileSync(adcFile, JSON.stringify({ quota_project_id: "adc-proj" }), "utf8");

    expect(
      detectGcpProject("flag-proj", {
        env: { GOOGLE_CLOUD_PROJECT: "env-proj" },
        adcPath: adcFile,
        readGcloudProject: () => "gcloud-proj",
      })
    ).toBe("flag-proj");
  });

  test("falls back from env to ADC quota_project_id to gcloud config", () => {
    const adcFile = join(dir, "adc.json");
    writeFileSync(adcFile, JSON.stringify({ quota_project_id: "adc-proj" }), "utf8");

    expect(
      detectGcpProject(undefined, {
        env: { GCP_PROJECT: "gcp-env-proj" },
        adcPath: adcFile,
        readGcloudProject: () => "gcloud-proj",
      })
    ).toBe("gcp-env-proj");

    expect(
      detectGcpProject(undefined, {
        env: {},
        adcPath: adcFile,
        readGcloudProject: () => "gcloud-proj",
      })
    ).toBe("adc-proj");

    expect(
      detectGcpProject(undefined, {
        env: {},
        adcPath: join(dir, "missing.json"),
        readGcloudProject: () => "gcloud-proj",
      })
    ).toBe("gcloud-proj");
  });

  test("resolves defaults for gemini-4-neon on global", () => {
    const cfg = resolveVertexConfig(
      {},
      {
        env: { GOOGLE_CLOUD_PROJECT: "demo-proj" },
        adcPath: join(dir, "missing.json"),
        readGcloudProject: () => null,
      }
    );
    expect(cfg).toEqual({
      project: "demo-proj",
      location: "global",
      model: "gemini-4-neon",
      thinkingLevel: ThinkingLevel.LOW,
    });
  });
});
