import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, Message, Model, Tool } from "@earendil-works/pi-ai";
import {
  buildExtraBody,
  getInitialSystemMessages,
  makeReplayDiagnostic,
  normalizeInputSchema,
  normalizeToolSchema,
  prepareFrames,
  prepareMessages,
  prepareNativeTranscript,
  prepareTools,
  TOOL_PREFIX,
} from "../src/transcript.ts";

const usage = {
  input: 1,
  output: 1,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 2,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

test("prepares replay frames and groups tool results", () => {
  const assistant: AssistantMessage = {
    role: "assistant",
    api: "test",
    provider: "claude-code",
    model: "sonnet",
    content: [
      { type: "thinking", thinking: "private", thinkingSignature: "signed" },
      { type: "text", text: "checking" },
      { type: "toolCall", id: "t1", name: "read", arguments: { path: "a" } },
      { type: "toolCall", id: "t2", name: "read", arguments: { path: "b" } },
    ],
    usage,
    stopReason: "toolUse",
    timestamp: 1,
  };
  const messages: Message[] = [
    { role: "system", content: "system", timestamp: 0 },
    { role: "user", content: "inspect", timestamp: 1 },
    assistant,
    {
      role: "toolResult",
      toolCallId: "t1",
      toolName: "read",
      content: [{ type: "text", text: "A" }],
      isError: false,
      timestamp: 2,
    },
    {
      role: "toolResult",
      toolCallId: "t2",
      toolName: "read",
      content: [{ type: "text", text: "B" }],
      isError: false,
      timestamp: 2,
    },
  ];

  const frames = prepareFrames(messages);
  assert.equal(frames.length, 3);
  assert.equal(frames[0]?.shouldQuery, false);
  assert.equal(frames[1]?.type, "assistant");
  // Claude Code strips signed thinking from turns whose model it can't confirm.
  assert.equal(frames[1]?.message.model, "sonnet");
  // The model that answered wins over the alias the turn was requested with.
  const answered = prepareFrames(messages.with(2, { ...assistant, model: "default", responseModel: "claude-opus-5-5" }));
  assert.equal(answered[1]?.message.model, "claude-opus-5-5");
  assert.equal((frames[1]?.message.content[2] as { name: string }).name, `${TOOL_PREFIX}read`);
  assert.equal(frames[2]?.message.content.length, 2);
  assert.equal(frames[2]?.shouldQuery, undefined);
});

test("drops blank user text that Claude Code would remove from its request", () => {
  const reply: AssistantMessage = {
    role: "assistant",
    api: "test",
    provider: "other",
    model: "other",
    content: [{ type: "text", text: "reply" }],
    usage,
    stopReason: "stop",
    timestamp: 1,
  };
  const messages: Message[] = [
    // An image sent without a prompt.
    { role: "user", content: [{ type: "text", text: "" }, { type: "image", mimeType: "image/png", data: "AA==" }], timestamp: 1 },
    reply,
    // An extension notification, then the bare user message that woke the agent.
    { role: "user", content: [{ type: "text", text: "process exited" }], timestamp: 2 },
    { role: "user", content: [{ type: "text", text: "" }], timestamp: 2 },
    { role: "user", content: " \n", timestamp: 2 },
    reply,
    // Text with content keeps its own whitespace.
    { role: "user", content: " continue\n", timestamp: 3 },
  ];

  assert.deepEqual(
    prepareFrames(messages).map((frame) => frame.message.content),
    [
      [{ type: "image", source: { type: "base64", media_type: "image/png", data: "AA==" } }],
      [{ type: "text", text: "reply" }],
      [{ type: "text", text: "process exited" }],
      [{ type: "text", text: "reply" }],
      [{ type: "text", text: " continue\n" }],
    ],
  );
});

test("replays native signed blocks only while the visible projection is unchanged", () => {
  const assistant: AssistantMessage = {
    role: "assistant",
    api: "test",
    provider: "claude-code",
    model: "sonnet",
    content: [
      { type: "thinking", thinking: "private", thinkingSignature: "signed" },
      { type: "text", text: "visible" },
    ],
    usage,
    stopReason: "stop",
    timestamp: 1,
  };
  const native = {
    id: "m1",
    model: "claude-sonnet-5-5",
    role: "assistant" as const,
    content: [
      { type: "thinking" as const, thinking: "private", signature: "signed", extra: "preserved" },
      { type: "text" as const, text: "visible" },
    ],
    stop_reason: "end_turn",
  };
  const nativeSystems = [{ role: "system", content: [{ type: "text", text: "environment" }] }];
  const fullDiagnostic = makeReplayDiagnostic(native, assistant, nativeSystems);
  assert.equal(fullDiagnostic.details.carrier.version, 1, "unrecognized native block metadata needs the full carrier");
  assistant.diagnostics = [fullDiagnostic as never];

  assert.deepEqual(getInitialSystemMessages([assistant]), nativeSystems);
  const original = prepareFrames([
    { role: "user", content: "go", timestamp: 0 },
    assistant,
    { role: "user", content: "again", timestamp: 2 },
  ]);
  assert.equal(original[1]?.message.model, native.model);
  assert.equal((original[1]?.message.content[0] as { extra?: string }).extra, "preserved");

  assistant.content[1] = { type: "text", text: "edited" };
  const edited = prepareFrames([
    { role: "user", content: "go", timestamp: 0 },
    assistant,
    { role: "user", content: "again", timestamp: 2 },
  ]);
  assert.deepEqual(edited[1]?.message.content, [{ type: "text", text: "edited" }]);
});

test("builds cache-stable native tool declarations and chronological system changes", () => {
  const alpha = {
    name: "alpha",
    description: "alpha",
    parameters: { type: "object", properties: {} },
  } as unknown as Tool;
  const beta = {
    name: "beta_".repeat(20),
    description: "beta",
    parameters: { type: "object", properties: {} },
  } as unknown as Tool;
  const assistant: AssistantMessage = {
    role: "assistant",
    api: "test",
    provider: "claude-code",
    model: "opus",
    content: [{ type: "toolCall", id: "tool_1", name: beta.name, arguments: {} }],
    usage,
    stopReason: "toolUse",
    timestamp: 3,
  };
  const messages: Message[] = [
    { role: "system", content: "base", toolsAdded: [alpha], timestamp: 0 },
    { role: "user", content: "first", timestamp: 1 },
    { role: "system", content: "beta is available", toolsAdded: [beta], timestamp: 2 },
    assistant,
    { role: "toolResult", toolCallId: "tool_1", toolName: beta.name, content: [{ type: "text", text: "ok" }], isError: false, timestamp: 4 },
    { role: "system", content: "beta is gone", toolsRemoved: [{ name: beta.name }], timestamp: 5 },
    { role: "user", content: "second", timestamp: 6 },
  ];

  const betaWireName = prepareTools([beta]).nativeTools[0]!.name;
  const plan = prepareNativeTranscript(messages, true)!;
  assert.deepEqual(prepareFrames(messages)[1]?.message.content, [
    { type: "tool_use", id: "tool_1", name: betaWireName, input: {} },
  ]);
  assert.deepEqual(
    plan.requestTools.map((tool) => [tool.name, tool.defer_loading ?? false]),
    [
      [`${TOOL_PREFIX}alpha`, false],
      ["__pi_deferred_placeholder__", true],
      [betaWireName, true],
    ],
  );
  assert.deepEqual(plan.requestTools[0]?.cache_control, { type: "ephemeral", ttl: "1h" });
  assert.equal(plan.systemInjections[0]?.beforeAssistant, 0);
  assert.deepEqual(plan.systemInjections[0]?.content, [
    { type: "text", text: "beta is available" },
    { type: "tool_addition", tool: { type: "tool_reference", name: betaWireName } },
  ]);
  assert.equal(plan.systemInjections[1]?.beforeAssistant, null);
  assert.deepEqual(plan.systemInjections[1]?.content, [
    { type: "text", text: "beta is gone" },
    { type: "tool_removal", tool: { type: "tool_reference", name: betaWireName } },
  ]);

  assert.equal(prepareNativeTranscript(messages, false), undefined);
  assert.equal(
    prepareNativeTranscript(
      [
        { role: "system", content: "base", timestamp: 0 },
        { role: "system", content: "late", toolsAdded: [alpha], timestamp: 1 },
        { role: "user", content: "go", timestamp: 2 },
      ],
      true,
    ),
    undefined,
  );
  assert.equal(
    prepareNativeTranscript(
      [
        ...messages,
        { role: "system", content: "", toolsAdded: [{ ...alpha, description: "changed" }], timestamp: 7 },
      ],
      true,
    ),
    undefined,
  );
});

test("normalizes tool schemas and builds native generation fields", () => {
  const tools = [
    {
      name: "probe",
      description: "probe",
      parameters: {
        type: "object",
        properties: { value: { anyOf: [{ type: "string" }, { type: "null" }] } },
        required: ["value"],
      },
    },
  ] as unknown as Tool[];
  const prepared = prepareTools(tools);
  assert.equal(prepared.manifest[0]?.name, "probe");
  assert.equal(prepared.nativeTools[0]?.name, `${TOOL_PREFIX}probe`);
  assert.deepEqual(
    normalizeInputSchema({ oneOf: [{ type: "object" }, { type: "string" }] }),
    { type: "object", properties: {} },
  );
  assert.deepEqual(buildExtraBody("claude-sonnet-5", prepared.nativeTools, { reasoning: "minimal" }), {
    tools: prepared.nativeTools,
    thinking: { type: "adaptive", display: "summarized" },
    output_config: { effort: "low" },
  });
  assert.deepEqual(buildExtraBody("claude-haiku-4-5-20251001", [], {}), {
    tools: [],
    thinking: { type: "disabled" },
    context_management: { edits: [] },
  });
  assert.deepEqual(buildExtraBody("claude-sonnet-5", [], {}), {
    tools: [],
    thinking: { type: "disabled" },
    context_management: { edits: [] },
  });
  // Opus 5.5 rejects `thinking.type: disabled` (issue #2).
  for (const id of ["claude-opus-5-5", "default", "claude-fable-5-1"]) {
    assert.deepEqual(buildExtraBody(id, [], {}), {
      tools: [],
      thinking: { type: "adaptive" },
      output_config: { effort: "low" },
    });
  }
});

/** Every parameter name a schema can carry, following nested combinators and local refs. */
function parameterNames(schema: unknown, root: unknown = schema, into = new Set<string>(), depth = 0): Set<string> {
  if (typeof schema !== "object" || schema === null || depth > 8) return into;
  const node = schema as Record<string, unknown>;
  if (typeof node.$ref === "string") {
    const match = /^#\/((?:\$defs|definitions))\/([^/]+)$/u.exec(node.$ref);
    const definitions = match && root && typeof root === "object" ? (root as Record<string, unknown>)[match[1]!] : undefined;
    const target = match && definitions && typeof definitions === "object" ? (definitions as Record<string, unknown>)[match[2]!] : undefined;
    return parameterNames(target, root, into, depth + 1);
  }
  const { properties } = node;
  if (properties && typeof properties === "object" && !Array.isArray(properties)) {
    for (const key of Object.keys(properties)) into.add(key);
  }
  for (const combinator of ["anyOf", "oneOf", "allOf"]) {
    const branches = node[combinator];
    if (Array.isArray(branches)) for (const branch of branches) parameterNames(branch, root, into, depth + 1);
  }
  return into;
}

test("a branch that is itself a combinator keeps its parameters", () => {
  // Reading only a branch's direct `properties` dropped these, and the note
  // still advertised the constraint, so the model was shown a schema that
  // could not express the branch.
  const cases: Array<{ label: string; schema: Record<string, unknown>; required?: string[] }> = [
    {
      label: "oneOf branch wrapping an allOf",
      schema: {
        oneOf: [
          {
            allOf: [
              { properties: { path: { type: "string" } }, required: ["path"] },
              { properties: { limit: { type: "number" } } },
            ],
          },
          { properties: { query: { type: "string" } }, required: ["query"] },
        ],
      },
    },
    {
      label: "anyOf branch referring to a def that wraps an allOf",
      schema: {
        $defs: { Wrapped: { allOf: [{ properties: { a: { type: "string" } }, required: ["a"] }] } },
        anyOf: [{ $ref: "#/$defs/Wrapped" }, { properties: { b: { type: "number" } } }],
      },
    },
    {
      label: "allOf containing a oneOf",
      schema: {
        allOf: [
          { properties: { a: { type: "string" } }, required: ["a"] },
          { oneOf: [{ properties: { c: { type: "boolean" } } }] },
        ],
      },
      required: ["a"],
    },
  ];

  for (const { label, schema, required } of cases) {
    const { schema: flat, note } = normalizeToolSchema(schema);
    const expected = [...parameterNames(schema)].sort();
    assert.deepEqual(Object.keys(flat.properties ?? {}).sort(), expected, label);
    assert.equal(flat.type, "object", label);
    assert.ok(note, `${label}: the constraint is still described`);
    if (required) assert.deepEqual(flat.required, required, `${label}: conjunctive requirements survive`);
  }
});

test("a recursive definition terminates", () => {
  const { schema: flat } = normalizeToolSchema({
    $defs: { Node: { properties: { name: { type: "string" } }, allOf: [{ $ref: "#/$defs/Node" }] } },
    oneOf: [{ $ref: "#/$defs/Node" }],
  });
  assert.deepEqual(Object.keys(flat.properties ?? {}), ["name"]);
});

test("flattens root schema combinators while preserving nested constraints", () => {
  const nested = normalizeInputSchema({
    type: "object",
    properties: {
      target: { anyOf: [{ type: "string" }, { type: "null" }] },
      mode: { oneOf: [{ const: "a" }, { const: "b" }] },
    },
    required: ["target"],
  });
  assert.deepEqual(nested, {
    type: "object",
    properties: {
      target: { type: "string" },
      mode: { oneOf: [{ const: "a" }, { const: "b" }] },
    },
    required: ["target"],
  });

  const flatted = normalizeToolSchema({
    $defs: {
      alpha: { type: "object", properties: { alpha: { type: "string" } }, required: ["alpha"] },
      beta: { type: "object", properties: { beta: { type: "number" } }, required: ["beta"] },
    },
    properties: { shared: { type: "boolean" } },
    oneOf: [{ $ref: "#/$defs/alpha" }, { $ref: "#/$defs/beta" }, { type: "string" }],
    description: "Original description.",
  });
  assert.equal(flatted.schema.type, "object");
  assert.equal("oneOf" in flatted.schema, false);
  assert.deepEqual(flatted.schema.properties, {
    shared: { type: "boolean" },
    alpha: { type: "string" },
    beta: { type: "number" },
  });
  assert.match(flatted.note ?? "", /Provide parameters for exactly one of: \(alpha\) or \(beta\)\./u);

  const allOf = normalizeToolSchema({
    type: "object",
    properties: { base: { type: "string" } },
    required: ["base"],
    allOf: [{ properties: { extra: { type: "number" } }, required: ["extra"] }],
  });
  assert.deepEqual(allOf.schema.required, ["base", "extra"]);
  assert.deepEqual(allOf.schema.properties, { base: { type: "string" }, extra: { type: "number" } });
  assert.match(allOf.note ?? "", /all listed parameters apply together/u);

  const prepared = prepareTools([
    {
      name: "probe",
      description: "Probe tool",
      parameters: { oneOf: [{ type: "object", properties: { a: { type: "string" } } }] },
    },
  ] as unknown as Tool[]);
  assert.match(prepared.manifest[0]?.description ?? "", /^Input constraint: .*\n\nProbe tool$/u);
  assert.equal(prepared.nativeTools[0]?.description, prepared.manifest[0]?.description);
});

test("keeps native replay only for the same model without changing the source history", () => {
  const model = { id: "sonnet", api: "claude-code-stream-json", provider: "claude-code", input: ["text", "image"] } as unknown as Model<any>;
  const assistant: AssistantMessage = {
    role: "assistant",
    api: model.api,
    provider: model.provider,
    model: model.id,
    content: [
      { type: "thinking", thinking: "[Reasoning redacted]", thinkingSignature: "opaque", redacted: true },
      { type: "text", text: "visible" },
    ],
    usage,
    stopReason: "stop",
    timestamp: 1,
  };
  const native = {
    role: "assistant" as const,
    content: [
      { type: "redacted_thinking" as const, data: "opaque" },
      { type: "text" as const, text: "visible" },
    ],
  };
  assistant.diagnostics = [makeReplayDiagnostic(native, assistant) as never];
  const messages: Message[] = [
    { role: "user", content: "go", timestamp: 0 },
    assistant,
    { role: "user", content: "again", timestamp: 2 },
  ];
  const original = structuredClone(messages);

  const sameModel = prepareFrames(prepareMessages(messages, model));
  assert.deepEqual(sameModel[1]?.message.content, native.content);
  const otherModel = prepareFrames(prepareMessages(messages, { ...model, id: "opus" }));
  assert.deepEqual(otherModel[1]?.message.content, [{ type: "text", text: "visible" }]);
  assert.deepEqual(messages, original);
});

test("keeps parallel foreign calls distinct and links reversed results after id normalization", () => {
  const model = { id: "sonnet", api: "claude-code", provider: "claude-code" } as Model<any>;
  const prefix = "x".repeat(64);
  const ids = ["a:b", "a/b", "a_b", "a_b_1", prefix + "a", prefix + "b", prefix];
  const assistant: AssistantMessage = {
    role: "assistant",
    api: "openai-responses",
    provider: "openai",
    model: "gpt-5",
    content: ids.map((id) => ({ type: "toolCall", id, name: "lookup", arguments: {} })),
    usage,
    stopReason: "toolUse",
    timestamp: 1,
  };
  const results = ids.map((id): Message => ({
    role: "toolResult",
    toolCallId: id,
    toolName: "lookup",
    content: [{ type: "text", text: id }],
    isError: false,
    timestamp: 2,
  }));
  const messages: Message[] = [
    { role: "user", content: "go", timestamp: 0 },
    assistant,
    ...[...results].reverse(),
    { ...assistant, content: assistant.content.slice(0, 1) },
    results[0]!,
  ];
  const original = structuredClone(messages);
  const frames = prepareFrames(prepareMessages(messages, model));
  const calls = frames[1]!.message.content as Array<{ id: string }>;
  const replies = frames[2]!.message.content as Array<{ tool_use_id: string; content: string }>;
  const mapped = calls.map((call) => call.id);
  assert.equal(new Set(mapped).size, ids.length);
  for (const id of mapped) assert.match(id, /^[a-zA-Z0-9_-]{1,64}$/u);
  ids.forEach((id, i) => {
    if (/^[a-zA-Z0-9_-]{1,64}$/u.test(id)) assert.equal(mapped[i], id);
  });
  assert.deepEqual(replies.map((r) => r.tool_use_id), [...mapped].reverse());
  assert.deepEqual(replies.map((r) => r.content), [...ids].reverse());
  // Without a colliding sibling in the next turn, keep the usual mapping.
  assert.equal((frames[3]!.message.content[0] as { id: string }).id, "a_b");
  assert.equal((frames[4]!.message.content[0] as { tool_use_id: string }).tool_use_id, "a_b");
  assert.deepEqual(prepareFrames(prepareMessages(messages, model)), frames);
  assert.deepEqual(messages, original);
});

test("normalizes foreign tool call ids and drops foreign reasoning before replay", () => {
  const id = "call_abc|fc_" + "x".repeat(400);
  const assistant: AssistantMessage = {
    role: "assistant",
    api: "openai-responses",
    provider: "openai",
    model: "gpt-5",
    content: [
      { type: "thinking", thinking: "", thinkingSignature: "encrypted" },
      { type: "thinking", thinking: "inspect the file", thinkingSignature: "foreign-thinking" },
      { type: "text", text: "checking", textSignature: "foreign-text" },
      { type: "toolCall", id, name: "read", arguments: { path: "a" }, thoughtSignature: "foreign-tool" },
    ],
    usage,
    stopReason: "toolUse",
    timestamp: 1,
  };
  const model = { id: "sonnet", api: "claude-code", provider: "claude-code", input: ["text", "image"] } as unknown as Model<any>;
  const messages: Message[] = [
    { role: "user", content: "go", timestamp: 0 },
    assistant,
    { role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: "A" }], isError: false, timestamp: 2 },
  ];
  const original = structuredClone(messages);
  const prepared = prepareMessages(messages, model);
  const content = (prepared[1] as AssistantMessage).content;
  assert.deepEqual(content[0], { type: "text", text: "checking" });
  assert.equal("thoughtSignature" in content[1]!, false);
  const frames = prepareFrames(prepared);

  const toolUse = frames[1]?.message.content as Array<{ type: string; id: string }>;
  assert.deepEqual(toolUse.map((block) => block.type), ["text", "tool_use"]);
  assert.match(toolUse[1]!.id, /^[a-zA-Z0-9_-]{1,64}$/u);
  assert.equal((frames[2]?.message.content[0] as { tool_use_id: string }).tool_use_id, toolUse[1]!.id);
  assert.deepEqual(messages, original);
});

test("drops interrupted assistant turns and answers unanswered tool calls", () => {
  const model = { id: "sonnet", api: "claude-code-stream-json", provider: "claude-code", input: ["text"] } as unknown as Model<any>;
  const assistant = (id: string, stopReason: AssistantMessage["stopReason"], ...calls: string[]): AssistantMessage => ({
    role: "assistant",
    api: model.api,
    provider: model.provider,
    model: model.id,
    content: calls.map((call) => ({ type: "toolCall" as const, id: call, name: "bash", arguments: { id } })),
    usage,
    stopReason,
    timestamp: 1,
  });
  const result = (id: string): Message => ({
    role: "toolResult",
    toolCallId: id,
    toolName: "bash",
    content: [{ type: "text", text: id }],
    isError: false,
    timestamp: 2,
  });
  const messages: Message[] = [
    { role: "user", content: "go", timestamp: 0 },
    assistant("a", "toolUse", "t1", "t2"),
    result("t1"),
    { role: "system", content: "update", timestamp: 2 },
    assistant("b", "aborted", "t3"),
    result("t3"),
    { role: "user", content: "it works now", timestamp: 3 },
    assistant("c", "error"),
  ];
  const original = structuredClone(messages);

  const prepared = prepareMessages(messages, model);
  assert.deepEqual(
    prepared.map((message) => (message.role === "toolResult" ? `result:${message.toolCallId}:${message.isError}` : message.role)),
    ["user", "assistant", "result:t1:false", "system", "result:t2:true", "user"],
  );
  const frames = prepareFrames(prepared);
  assert.deepEqual(frames.map((frame) => frame.type), ["user", "assistant", "user"]);
  assert.deepEqual(
    (frames[2]!.message.content as Array<{ type: string; tool_use_id?: string }>).map((block) => block.tool_use_id ?? block.type),
    ["t1", "t2", "text"],
  );
  assert.deepEqual(messages, original);
});

test("flattens an error tool result with images to text, as Claude Code sends it", () => {
  const messages: Message[] = [
    { role: "user", content: "shoot", timestamp: 1 },
    {
      role: "assistant",
      api: "test",
      provider: "claude-code",
      model: "sonnet",
      content: [{ type: "toolCall", id: "t1", name: "codemode", arguments: {} }],
      usage,
      stopReason: "toolUse",
      timestamp: 2,
    },
    {
      role: "toolResult",
      toolCallId: "t1",
      toolName: "codemode",
      content: [
        { type: "text", text: "Script failed" },
        { type: "text", text: "[Image saved to a.jpg]" },
        { type: "image", data: "a", mimeType: "image/jpeg" },
        { type: "text", text: "Script error" },
      ],
      isError: true,
      timestamp: 3,
    },
  ];

  const result = prepareFrames(messages)[2]?.message.content[0] as { content: unknown; is_error: boolean };
  assert.equal(result.is_error, true);
  assert.equal(result.content, "Script failed\n[Image saved to a.jpg]\nScript error");
});

function tool(name: string): Tool {
  return { name, description: name, parameters: { type: "object", properties: {} } } as unknown as Tool;
}

test("keeps valid names and aliases long names without conflating shared prefixes", () => {
  const prefix = "x".repeat(50);
  const names = [prefix, prefix + "a", prefix.repeat(2), "probe.v2"];
  const { manifest, nativeTools, piNames } = prepareTools(names.map(tool));
  assert.equal(manifest[0]?.name, prefix);
  manifest.forEach(({ name }, i) => {
    assert.match(name, /^[A-Za-z0-9_-]{1,50}$/u);
    assert.equal(nativeTools[i]?.name, TOOL_PREFIX + name);
    assert.equal(piNames.get(name), names[i]);
  });
  assert.throws(() => prepareTools([tool("probe"), tool("probe")]), /Duplicate/);
});

test("recovers interrupted history, fills missing results and ignores orphaned or duplicate results", () => {
  const model = { id: "claude-sonnet-5-5", api: "claude-code-stream-json", provider: "claude-code" } as Model<any>;
  const call = (id: string) => ({ type: "toolCall" as const, id, name: "read", arguments: {} });
  const assistant: AssistantMessage = {
    role: "assistant", model: model.id, api: model.api, provider: model.provider,
    timestamp: 2, usage, stopReason: "toolUse", content: [call("answered"), call("missing")],
  };
  const result = (id: string): Message => ({
    role: "toolResult", toolCallId: id, toolName: "read", timestamp: 3, isError: false,
    content: [{ type: "text", text: "result" }],
  });
  const history: Message[] = [
    { role: "user", timestamp: 1, content: "first" }, assistant, result("answered"), result("answered"),
    { ...assistant, stopReason: "aborted", content: [call("partial")] }, result("partial"),
    { role: "user", timestamp: 4, content: "next" },
  ];
  const original = structuredClone(history);
  const frames = prepareFrames(prepareMessages(history, model));
  assert.equal(frames.length, 3);
  assert.equal(frames[1]!.message.model, "claude-sonnet-5-5");
  assert.deepEqual(frames[2]!.message.content, [
    { type: "tool_result", tool_use_id: "answered", content: "result", is_error: false },
    { type: "tool_result", tool_use_id: "missing", content: "No result provided", is_error: true },
    { type: "text", text: "next" },
  ]);
  assert.deepEqual(history, original);
});

test("drops blank blocks and native empty turns without joining words across prompts", () => {
  const frames = prepareFrames([
    { role: "user", timestamp: 1, content: [{ type: "text", text: " " }, { type: "text", text: "summarize" }] },
    { role: "assistant", timestamp: 2, provider: "claude-code", api: "claude-code-stream-json",
      model: "default", content: [{ type: "text", text: "(no content)" }], usage, stopReason: "stop" },
    { role: "user", timestamp: 3, content: "notes" },
  ]);
  assert.deepEqual(frames, [{ type: "user", message: { role: "user", content: [
    { type: "text", text: "summarize" }, { type: "text", text: "\n\nnotes" },
  ] } }]);
});

test("uses text for failed tool results with images but keeps successful image results", () => {
  const content = [
    { type: "text" as const, text: "partial output" },
    { type: "image" as const, data: "AAAA", mimeType: "image/png" },
    { type: "text" as const, text: "tool failed" },
  ];
  const frames = (isError: boolean) => prepareFrames([{
    role: "toolResult", toolCallId: "t1", toolName: "preview", timestamp: 1, content, isError,
  }]);
  assert.deepEqual(frames(true)[0]!.message.content, [{
    type: "tool_result", tool_use_id: "t1", is_error: true, content: "partial output\ntool failed",
  }]);
  assert.deepEqual((frames(false)[0]!.message.content[0] as { content: { type: string }[] }).content.map(({ type }) => type),
    ["text", "image", "text"]);
});

test("separates a cancelled prompt from its follow-up without replaying partial output", () => {
  const model = { id: "claude-haiku-4-5-20251001", api: "claude-code-stream-json", provider: "claude-code" } as Model<any>;
  const history: Message[] = [
    { role: "user", timestamp: 1, content: "count" },
    { role: "assistant", timestamp: 2, provider: model.provider, api: model.api, model: model.id, usage,
      stopReason: "aborted", content: [{ type: "text", text: "1 2 3" }, { type: "toolCall", name: "read", id: "partial", arguments: {} }] },
    { role: "user", timestamp: 3, content: "recall the marker" },
  ];
  const original = structuredClone(history);
  const frames = prepareFrames(prepareMessages(history, model));
  assert.deepEqual(frames.map(f => [f.type, f.shouldQuery, f.message.content]), [
    ["user", false, [{ type: "text", text: "count" }]],
    ["assistant", undefined, [{ type: "text", text: "[Response interrupted by user.]" }]],
    ["user", undefined, [{ type: "text", text: "recall the marker" }]],
  ]);
  assert.deepEqual(history, original);
});

test("system updates do not erase an interruption, and a successful retry supersedes it", () => {
  const model = { id: "claude-haiku-4-5-20251001", api: "claude-code-stream-json", provider: "claude-code" } as Model<any>;
  const prompt: Message = { role: "user", timestamp: 1, content: "count" };
  const update: Message = { role: "system", timestamp: 2, content: "Updated instructions" };
  const aborted: AssistantMessage = { role: "assistant", timestamp: 3, provider: model.provider,
    api: model.api, model: model.id, usage, stopReason: "aborted", content: [] };
  const next: Message = { role: "user", timestamp: 5, content: "new task" };
  const interrupted = [prompt, update, aborted];
  const prepare = (messages: Message[]) => prepareFrames(prepareMessages(messages, model));
  assert.deepEqual(prepare(interrupted).map(f => f.type), ["user"], "a retry needs the original prompt, not a trailing marker");
  assert.deepEqual(prepare([...interrupted, next]).map(f => f.type), ["user", "assistant", "user"]);
  const retried: AssistantMessage = { ...aborted, timestamp: 4, stopReason: "stop", content: [{ type: "text", text: "done" }] };
  assert.deepEqual(prepare([...interrupted, retried, next]), prepare([prompt, update, retried, next]));
});

test("round-trips persisted compact and full replay carriers without changing native block bytes", () => {
  const alias = "mcp__" + "long-tool-".repeat(7);
  const visible = ["", "hello", " Unicode 🐙\n", " ", "x".repeat(8192)];
  const signed = ["none", "thinking", "empty thinking", "redacted"] as const;
  const toolModes = ["none", "plain", "direct", "unknown-field"] as const;
  let compact = 0;
  let full = 0;
  for (const text of visible) for (const thinking of signed) for (const mode of toolModes) {
    const output: AssistantMessage = {
      role: "assistant", provider: "claude-code", api: "claude-code-stream-json", model: "default",
      usage, stopReason: "stop", timestamp: 1, content: [],
    };
    const native: Parameters<typeof makeReplayDiagnostic>[0] = {
      role: "assistant", model: "claude-opus-5-5", content: [],
    };
    if (thinking === "redacted") {
      output.content.push({ type: "thinking", thinking: "[Reasoning redacted]", redacted: true, thinkingSignature: "opaque" });
      native.content.push({ type: "redacted_thinking", data: "opaque" });
    } else if (thinking !== "none") {
      const thought = thinking === "thinking" ? "private" : "";
      output.content.push({ type: "thinking", thinking: thought, thinkingSignature: "signed" });
      native.content.push({ type: "thinking", thinking: thought, signature: "signed" });
    }
    if (text) {
      output.content.push({ type: "text", text });
      native.content.push({ type: "text", text });
    }
    if (mode !== "none") {
      // Obtain the public inventory's name to simulate an echoed MCP call.
      const name = prepareTools([tool(alias)]).nativeTools[0]!.name as string;
      const input = { nested: ["雪", null, { flag: true }] };
      output.content.push({ type: "toolCall", id: "t1", name: alias, arguments: input });
      native.content.push({ type: "tool_use", id: "t1", name, input,
        ...(mode === "direct" ? { caller: { type: "direct" } } : {}),
        ...(mode === "unknown-field" ? { new_field: true } : {}),
      });
    }
    const snapshot = [{ role: "system", content: "snapshot" }];
    const diagnostic = makeReplayDiagnostic(native, output, snapshot);
    if (diagnostic.details.carrier.version === 2) compact++;
    else full++;
    const expectFull = mode === "unknown-field" || (!!text && !text.trim());
    assert.equal(diagnostic.details.carrier.version, expectFull ? 1 : 2);
    const persisted: AssistantMessage = JSON.parse(JSON.stringify({ ...output, diagnostics: [diagnostic] }));
    assert.deepEqual(getInitialSystemMessages([persisted]), snapshot);
    const messages: Message[] = [{ role: "user", timestamp: 0, content: "start" }, persisted,
      { role: "user", timestamp: 2, content: "continue" }];
    const replay = prepareFrames(messages).find((frame) => frame.type === "assistant");
    if (native.content.length) assert.equal(replay?.message.model, native.model);
    assert.equal(JSON.stringify(replay?.message.content ?? []), JSON.stringify(native.content));
    if (!expectFull && thinking !== "none") {
      persisted.content.push({ type: "text", text: "edited" });
      const edited = prepareFrames(messages).find((frame) => frame.type === "assistant");
      assert.ok(edited);
      assert.doesNotMatch(JSON.stringify(edited.message.content), /"(?:redacted_)?thinking"/u);
      if (mode === "direct") {
        const call = (edited.message.content as typeof native.content).find((block) => block.type === "tool_use");
        assert.ok(call);
        assert.equal(call.caller, undefined, "edited turns use the ordinary canonical replay path");
      }
    }
  }
  assert.ok(compact > full);
});

test("counts the interruption marker as the assistant boundary a native plan names", () => {
  // A native system injection is addressed by assistant ordinal, and the marker is
  // a real assistant turn on the wire. If the plan skipped it, the note would be
  // addressed past the follow-up prompt instead of before it.
  const model = { id: "claude-opus-5-5", api: "claude-code", provider: "claude-code" } as Model<any>;
  const aborted: AssistantMessage = {
    role: "assistant", provider: model.provider, api: model.api, model: model.id, usage,
    stopReason: "aborted", timestamp: 3,
    content: [{ type: "text", text: "1 2 3" }],
  };
  const history: Message[] = [
    { role: "system", content: "base", toolsAdded: [tool("alpha")], timestamp: 0 },
    { role: "user", content: "count", timestamp: 1 },
    { role: "system", content: "beta is available", toolsAdded: [tool("beta")], timestamp: 2 },
    aborted,
    { role: "user", content: "recall the marker", timestamp: 4 },
  ];

  const prepared = prepareMessages(history, model);
  const assistants = prepareFrames(prepared).filter((frame) => frame.type === "assistant");
  assert.equal(assistants.length, 1);
  assert.deepEqual(assistants[0]?.message.content, [{ type: "text", text: "[Response interrupted by user.]" }]);

  const plan = prepareNativeTranscript(prepared, true)!;
  assert.equal(plan.systemInjections.length, 1);
  assert.equal(plan.systemInjections[0]?.beforeAssistant, 0, "the note belongs before the marker, not at the tail");
});
