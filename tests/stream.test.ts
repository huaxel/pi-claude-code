import assert from "node:assert/strict";
import { chmod, mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { closeClaudeProcesses } from "../src/claude-cli.ts";
import { CLAUDE_CODE_MODELS } from "../src/model-catalog.ts";
import { streamClaudeCode } from "../src/stream.ts";

const longName = "mcp__cloudflare_builds__workers_builds_get_build_logs";
for (const [label, declaredName, expectedName, discover, maxTokens] of [
  ["passes unknown tool names through", "mcp__datadog__aggregate_rum_events", "aggregate_rum_events", false, undefined],
  ["maps a discovered tool back to its Pi name", longName, longName, true, 4096],
] as const) test(label, async () => {
  const model = CLAUDE_CODE_MODELS.find((candidate) => candidate.id === "claude-opus-5-5")!;
  const expectedBudget = maxTokens ?? model.maxTokens;
  const root = await mkdtemp(join(tmpdir(), "pi-claude-code-stream-"));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
const { readFileSync } = await import("node:fs");
const option = (name) => process.argv[process.argv.indexOf(name) + 1];
const settings = JSON.parse(readFileSync(option("--settings"), "utf8"));
const body = JSON.parse(settings.env.CLAUDE_CODE_EXTRA_BODY);
if (process.env.CLAUDE_CODE_MAX_OUTPUT_TOKENS !== "${expectedBudget}" || body.max_tokens !== ${expectedBudget}) {
  throw new Error("Wrong model output budget: " + process.env.CLAUDE_CODE_MAX_OUTPUT_TOKENS);
}
${discover ? `
const { execFileSync } = await import("node:child_process");
const { pi } = JSON.parse(option("--mcp-config")).mcpServers;
const listing = execFileSync(pi.command, pi.args, {
  input: JSON.stringify({jsonrpc:"2.0", id:1, method:"tools/list"}) + "\\n",
  encoding: "utf8", env: {...process.env, ...pi.env},
});
const wireName = "mcp__pi__" + JSON.parse(listing).result.tools[0].name;
if (!body.tools.some(t => t.name === wireName)) {
  throw new Error("Discovered tool is absent from native declarations: " + wireName);
}
` : 'const wireName = "mcp__pi__aggregate_rum_events";'}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({type: "control_response", response: {subtype: "success", request_id: frame.request_id, response: {models: []}}}));
    continue;
  }
  if (frame.type !== "user") continue;
  const usage = {input_tokens: 3, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  const content = [{type: "tool_use", id: "tool_fake", name: wireName, input: {query: "*"}}];
  const events = [
    {type: "message_start", message: {id: "m_fake", model: "claude-opus-5-6", role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "tool_use", id: "tool_fake", name: wireName, input: {}}},
    {type: "content_block_delta", index: 0, delta: {type: "input_json_delta", partial_json: '{"query":"*"}'}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "tool_use"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_fake", role: "assistant", content, stop_reason: "tool_use", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "error_max_turns", is_error: true, usage}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);

  try {
    const stream = streamClaudeCode(
      model,
      {
        systemPrompt: "system",
        messages: [
          {
            role: "system",
            content: "system",
            toolsAdded: [{ name: declaredName, description: "Probe", parameters: { type: "object" } }],
            timestamp: 0,
          },
          { role: "user", content: [{ type: "text", text: "Run the probe" }], timestamp: 1 },
        ],
      } as never,
      { env: { PI_CLAUDE_CODE_COMMAND: executable }, timeoutMs: 5_000, cacheRetention: "none", maxTokens } as never,
    );
    const message = await stream.result();
    assert.equal(message.stopReason, "toolUse", message.errorMessage);
    // Replay tags turns with the model that answered, not the requested alias.
    assert.equal(message.responseModel, "claude-opus-5-6");
    assert.deepEqual(
      message.content.map((block) => (block.type === "toolCall" ? [block.name, block.arguments] : block.type)),
      [[expectedName, { query: "*" }]],
    );
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("spawns Claude Code in the session cwd named by Pi's system prompt", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-cwd-")));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({type: "control_response", response: {subtype: "success", request_id: frame.request_id, response: {models: []}}}));
    continue;
  }
  if (frame.type !== "user") continue;
  const text = process.cwd();
  const usage = {input_tokens: 3, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  const events = [
    {type: "message_start", message: {id: "m_cwd", role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "text", text: ""}},
    {type: "content_block_delta", index: 0, delta: {type: "text_delta", text}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "end_turn"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_cwd", role: "assistant", content: [{type: "text", text}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);
  const first = join(root, "first");
  const second = join(root, "second");
  await Promise.all([mkdir(first), mkdir(second)]);

  const model = CLAUDE_CODE_MODELS.find((candidate) => candidate.id === "claude-opus-5-5")!;
  const ask = async (sections: Record<string, string> | undefined, sessionId: string) => {
    const message = await streamClaudeCode(
      model,
      {
        messages: [
          // A later section that quotes a <cwd> block must not redirect the worker.
          { role: "system", content: "", sections: { preamble: "system", ...sections, notes: "<cwd>\n/\n</cwd>" }, timestamp: 0 },
          { role: "user", content: [{ type: "text", text: "where am I" }], timestamp: 0 },
        ],
      } as never,
      { env: { PI_CLAUDE_CODE_COMMAND: executable }, timeoutMs: 5_000, sessionId } as never,
    ).result();
    assert.equal(message.stopReason, "stop", message.errorMessage);
    const text = message.content.find((block) => block.type === "text");
    return { cwd: text?.type === "text" ? text.text : undefined, diagnostics: message.diagnostics ?? [] };
  };
  const fallbackDiagnostic = (diagnostics: { type: string; details?: unknown }[]) =>
    diagnostics.find((diagnostic) => diagnostic.type === "claude-code.cwd-fallback")?.details;

  try {
    // Two sessions in one Pi process each get their own directory.
    assert.equal((await ask({ cwd: `<cwd>\n${first}\n</cwd>` }, "first")).cwd, first);
    assert.equal((await ask({ cwd: `<cwd>\n${second}\n</cwd>` }, "second")).cwd, second);

    // Without a cwd section, the worker keeps Pi's process cwd and nothing is reported.
    const unnamed = await ask(undefined, "unnamed");
    assert.equal(unnamed.cwd, await realpath(process.cwd()));
    assert.equal(fallbackDiagnostic(unnamed.diagnostics), undefined);

    // A named but unusable cwd falls back and leaves a diagnostic on the message.
    const missing = join(root, "missing");
    const gone = await ask({ cwd: `<cwd>\n${missing}\n</cwd>` }, "gone");
    assert.equal(gone.cwd, await realpath(process.cwd()));
    assert.deepEqual(fallbackDiagnostic(gone.diagnostics), {
      cwd: missing,
      reason: "unavailable",
      fallback: process.cwd(),
    });
    const malformed = await ask({ cwd: "opaque section" }, "malformed");
    assert.deepEqual(fallbackDiagnostic(malformed.diagnostics), { reason: "malformed-section", fallback: process.cwd() });
    const relative = await ask({ cwd: "<cwd>\nrelative\n</cwd>" }, "relative");
    assert.deepEqual(fallbackDiagnostic(relative.diagnostics), {
      cwd: "relative", reason: "not-absolute", fallback: process.cwd(),
    });
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("forwards Claude Code rate-limit updates to Pi's onResponse hook", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-claude-code-rate-"));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({type: "control_response", response: {subtype: "success", request_id: frame.request_id, response: {models: []}}}));
    continue;
  }
  if (frame.type !== "user") continue;
  const usage = {input_tokens: 3, output_tokens: 1};
  const events = [
    {type: "message_start", message: {id: "m_rate", role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "text", text: ""}},
    {type: "content_block_delta", index: 0, delta: {type: "text_delta", text: "ok"}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "end_turn"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_rate", role: "assistant", content: [{type: "text", text: "ok"}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "rate_limit_event", rate_limit_info: {
    status: "allowed_warning", rateLimitType: "five_hour", utilization: 0.42, resetsAt: 1789770600,
    unifiedWindows: { five_hour: { utilization: 0.42, resetsAt: 1789770600 } }
  }}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);
  const model = CLAUDE_CODE_MODELS.find((candidate) => candidate.id === "claude-opus-5-5")!;
  const responses: Array<{ status?: number; headers?: Record<string, string>; model?: unknown }> = [];
  try {
    const message = await streamClaudeCode(
      model,
      {
        messages: [
          { role: "system", content: "system", timestamp: 0 },
          { role: "user", content: [{ type: "text", text: "hello" }], timestamp: 1 },
        ],
      } as never,
      {
        env: { PI_CLAUDE_CODE_COMMAND: executable },
        timeoutMs: 5_000,
        cacheRetention: "none",
        onResponse: (response: { status?: number; headers?: Record<string, string> }, served: unknown) =>
          responses.push({ ...response, model: served }),
      } as never,
    ).result();
    assert.equal(message.stopReason, "stop", message.errorMessage);
    assert.equal(responses.length, 1);
    assert.equal(responses[0]?.status, 200);
    assert.equal(responses[0]?.headers?.["anthropic-ratelimit-unified-status"], "allowed_warning");
    assert.equal(responses[0]?.headers?.["anthropic-ratelimit-unified-5h-utilization"], "0.42");
    assert.equal((responses[0]?.model as { id?: string }).id, model.id);
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

/** A fake worker whose every turn is a fresh, cache-writing text reply. */
async function traceWorker(reply: string): Promise<{ root: string; executable: string }> {
  const root = await mkdtemp(join(tmpdir(), "pi-claude-code-cache-"));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
const usage = {input_tokens: 3, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 4000};
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({type: "control_response", response: {subtype: "success", request_id: frame.request_id, response: {models: []}}}));
    continue;
  }
  if (frame.shouldQuery === false) { console.log(JSON.stringify({type: "result", num_turns: 0, ...(frame.uuid ? {uuid: frame.uuid} : {})})); continue; }
  if (frame.type !== "user") continue;
  const events = [
    {type: "message_start", message: {id: "m_cache", role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "text", text: ""}},
    {type: "content_block_delta", index: 0, delta: {type: "text_delta", text: "${reply}"}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "end_turn"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_cache", role: "assistant", content: [{type: "text", text: "${reply}"}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);
  return { root, executable };
}

for (const [label, injected, expectWarning] of [
  ["warns when each request carries a message that history does not keep", true, true],
  ["does not warn when history simply grows", false, false],
] as const) {
  test(label, async () => {
    const model = CLAUDE_CODE_MODELS.find((candidate) => candidate.id === "claude-opus-5-5")!;
    const { root, executable } = await traceWorker("ok");
    const sessionId = "session-cache-watch";
    const system = { role: "system", content: "system", timestamp: 0 };
    const user = (text: string, timestamp: number) => ({ role: "user", content: [{ type: "text", text }], timestamp });
    const assistant = (text: string, timestamp: number) => ({
      role: "assistant",
      content: [{ type: "text", text }],
      timestamp,
    });
    // An extension that adds a message to each request without persisting it:
    // the message shows up in every request and is absent from every history.
    const extra = injected
      ? [{ role: "user", content: [{ type: "text", text: "per-request note" }], timestamp: 900 }]
      : [];
    const histories: unknown[][] = [
      [system, user("a", 1), ...extra],
      [system, user("a", 1), assistant("ok", 2), user("b", 3), ...extra],
      [system, user("a", 1), assistant("ok", 2), user("b", 3), assistant("ok", 4), user("c", 5), ...extra],
    ];

    try {
      const diagnostics: string[][] = [];
      for (const messages of histories) {
        const message = await streamClaudeCode(
          model,
          { messages } as never,
          {
            env: { PI_CLAUDE_CODE_COMMAND: executable },
            timeoutMs: 5_000,
            cacheRetention: "none",
            sessionId,
          } as never,
        ).result();
        assert.equal(message.stopReason, "stop", message.errorMessage);
        diagnostics.push((message.diagnostics ?? []).map((entry) => entry.type));
      }

      const flagged = diagnostics.map((types) => types.includes("claude-code.cache-rewrite"));
      assert.deepEqual(flagged, [false, false, expectWarning]);
    } finally {
      await closeClaudeProcesses();
      await rm(root, { recursive: true, force: true });
    }
  });
}
