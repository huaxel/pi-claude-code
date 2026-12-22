/**
 * Contract checks against the Claude Code binary installed on this machine.
 *
 * These pin the wire behavior this extension depends on: our launcher's flags,
 * stream-json framing, the request shape the relay rewrites, and the response
 * events we translate. They talk to a local stub upstream, so they never spend
 * quota, and they are opt-in because they need a logged-in `claude` on PATH:
 *
 *   PI_CLAUDE_CODE_CONTRACT=1 npm test
 *
 * Run them after upgrading Claude Code to see which assumption broke.
 */

import assert from "node:assert/strict";
import * as http from "node:http";
import { execFile } from "node:child_process";
import { mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { closeClaudeProcesses, runClaudeRequest } from "../src/claude-cli.ts";

const run = promisify(execFile);

async function installedClaude(): Promise<string | undefined> {
  const command = process.env.PI_CLAUDE_CODE_COMMAND?.trim() || "claude";
  try {
    await run(command, ["--version"], { timeout: 20_000 });
    return command;
  } catch {
    return undefined;
  }
}

const enabled = process.env.PI_CLAUDE_CODE_CONTRACT === "1";
// Only probe for the binary when the checks are actually requested.
const command = enabled ? await installedClaude() : undefined;
const skip = !enabled
  ? "set PI_CLAUDE_CODE_CONTRACT=1 to run checks against the installed Claude Code"
  : command
    ? false
    : "no claude binary on PATH";

function sse(events: unknown[]): string {
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("");
}

test("reports the Claude Code version this contract was written against", { skip }, async (context) => {
  const { stdout } = await run(command!, ["--version"], { timeout: 20_000 });
  assert.match(stdout, /Claude Code/u);
  context.diagnostic(stdout.trim());
});

test("serves one turn from a stubbed upstream with the request shape the relay builds", { skip }, async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const upstream = http.createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    bodies.push(JSON.parse(body) as Record<string, unknown>);
    const usage = { input_tokens: 7, output_tokens: 3, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
    response.writeHead(200, { "content-type": "text/event-stream", "request-id": "req_contract" });
    response.end(
      sse([
        { type: "message_start", message: { id: "m_contract", role: "assistant", content: [], usage } },
        { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
        { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "contract ok" } },
        { type: "content_block_stop", index: 0 },
        { type: "message_delta", delta: { stop_reason: "end_turn" }, usage },
        { type: "message_stop" },
      ]),
    );
  });
  await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
  const port = (upstream.address() as { port: number }).port;
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-contract-")));

  try {
    const response = await runClaudeRequest({
      model: "claude-sonnet-4-5-20250929",
      cwd: root,
      frames: [
        {
          type: "user",
          message: { role: "user", content: [{ type: "text", text: "contract probe" }] },
        } as never,
      ],
      systemPrompt: "Pi system prompt",
      manifest: [{ name: "mcp__pi__bash", description: "Run a shell command", inputSchema: { type: "object" } }],
      // The extension declares native tools through the extra body; the MCP
      // inventory only tells the worker which tools exist.
      extraBody: {
        tools: [
          {
            name: "mcp__pi__bash",
            description: "Run a shell command",
            input_schema: { type: "object", properties: {} },
            cache_control: { type: "ephemeral" },
          },
        ],
      },
      env: { PI_CLAUDE_CODE_COMMAND: command },
      upstreamUrl: `http://127.0.0.1:${port}`,
      timeoutMs: 90_000,
    });

    assert.equal(bodies.length, 1, "the worker sent exactly one Messages request");
    const body = bodies[0]!;
    const messages = body.messages as Array<{ role: string; content: Array<{ type: string; text?: string }> }>;
    assert.equal(messages.length, 1);
    assert.equal(messages[0]!.role, "user");
    assert.equal(messages[0]!.content[0]!.text, "contract probe", "Claude Code's own reminders are stripped");
    const system = JSON.stringify(body.system ?? "");
    assert.match(system, /Pi system prompt/u);
    const tools = body.tools as Array<{ name: string }>;
    assert.ok(
      tools.some((tool) => tool.name === "mcp__pi__bash"),
      `Pi tools are declared to the worker: ${tools.map((tool) => tool.name).join(", ")}`,
    );

    const text = response.message.content.map((block) => (block.type === "text" ? block.text : "")).join("");
    assert.equal(text, "contract ok");
    assert.equal(response.message.stop_reason, "end_turn");
    assert.equal(response.usage.cache_read_input_tokens, 0);
  } finally {
    closeClaudeProcesses();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});
