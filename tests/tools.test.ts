import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { executeTool, MAX_BASH_OUTPUT_CHARS } from "../src/tools.ts";

let workspace: string;

beforeEach(() => {
  workspace = mkdtempSync(join(tmpdir(), "harness-tools-"));
});

afterEach(() => {
  rmSync(workspace, { recursive: true, force: true });
});

describe("read tool", () => {
  test("reads numbered lines with offset and limit pagination", async () => {
    writeFileSync(join(workspace, "notes.txt"), "alpha\nbeta\ngamma\ndelta\nepsilon", "utf8");

    const page1 = await executeTool("read", { path: "notes.txt", offset: 2, limit: 2 }, workspace);
    expect(page1.isError).toBe(false);
    expect(page1.output).toContain("2: beta");
    expect(page1.output).toContain("3: gamma");
    expect(page1.output).toContain("offset=4");
    expect(page1.output).not.toContain("1: alpha");
    expect(page1.output).not.toContain("4: delta");
  });

  test("lists entries when target path is a directory", async () => {
    writeFileSync(join(workspace, "b.txt"), "hi", "utf8");
    await executeTool("write", { path: "sub/a.txt", content: "nested" }, workspace);

    const res = await executeTool("read", { path: "." }, workspace);
    expect(res.isError).toBe(false);
    expect(res.output).toBe("b.txt\nsub/");
  });

  test("returns error for missing file", async () => {
    const res = await executeTool("read", { path: "does_not_exist.txt" }, workspace);
    expect(res.isError).toBe(true);
    expect(res.output).toContain("Failed to stat");
  });
});

describe("write tool", () => {
  test("creates parent directories and writes UTF-8 content", async () => {
    const res = await executeTool(
      "write",
      { path: "nested/dir/hello.ts", content: "export const x = 42;\n" },
      workspace
    );
    expect(res.isError).toBe(false);
    expect(readFileSync(join(workspace, "nested/dir/hello.ts"), "utf8")).toBe(
      "export const x = 42;\n"
    );
  });
});

describe("edit tool", () => {
  test("performs unique exact replacement and preserves literal $ tokens", async () => {
    writeFileSync(join(workspace, "code.ts"), "const price = 10;\nconst label = 'ok';\n", "utf8");

    const res = await executeTool(
      "edit",
      { path: "code.ts", old_string: "const price = 10;", new_string: "const price = '$& $1';" },
      workspace
    );
    expect(res.isError).toBe(false);
    expect(readFileSync(join(workspace, "code.ts"), "utf8")).toBe(
      "const price = '$& $1';\nconst label = 'ok';\n"
    );
  });

  test("fails when old_string is ambiguous unless replace_all is true", async () => {
    writeFileSync(join(workspace, "dup.txt"), "foo\nbar\nfoo\n", "utf8");

    const fail = await executeTool(
      "edit",
      { path: "dup.txt", old_string: "foo", new_string: "baz" },
      workspace
    );
    expect(fail.isError).toBe(true);
    expect(fail.output).toContain("matched 2 times");

    const ok = await executeTool(
      "edit",
      { path: "dup.txt", old_string: "foo", new_string: "baz", replace_all: true },
      workspace
    );
    expect(ok.isError).toBe(false);
    expect(readFileSync(join(workspace, "dup.txt"), "utf8")).toBe("baz\nbar\nbaz\n");
  });

  test("fails cleanly when old_string is missing", async () => {
    writeFileSync(join(workspace, "file.txt"), "hello world", "utf8");
    const res = await executeTool(
      "edit",
      { path: "file.txt", old_string: "absent", new_string: "present" },
      workspace
    );
    expect(res.isError).toBe(true);
    expect(res.output).toContain("not found");
  });
});

describe("bash tool", () => {
  test("captures exit_code, stdout, and stderr", async () => {
    const res = await executeTool("bash", { command: "echo out_line && echo err_line >&2 && exit 3" }, workspace);
    expect(res.isError).toBe(false);
    expect(res.exitCode).toBe(3);
    expect(res.output).toContain("exit_code: 3");
    expect(res.output).toContain("out_line");
    expect(res.output).toContain("err_line");
  });

  test("kills commands that exceed timeout_ms", async () => {
    const res = await executeTool("bash", { command: "sleep 5", timeout_ms: 150 }, workspace);
    expect(res.isError).toBe(true);
    expect(res.output).toContain("timed out");
  });

  test("truncates oversized stdout in the middle", async () => {
    const res = await executeTool(
      "bash",
      { command: `python3 -c 'print("A" * ${MAX_BASH_OUTPUT_CHARS + 5000})'` },
      workspace
    );
    expect(res.isError).toBe(false);
    expect(res.output).toContain("chars omitted");
    expect(res.output.length).toBeLessThan(MAX_BASH_OUTPUT_CHARS + 200);
  });

  test("returns error for unknown tool name", async () => {
    const res = await executeTool("nonexistent", {}, workspace);
    expect(res.isError).toBe(true);
    expect(res.output).toContain("Unknown tool");
  });
});
