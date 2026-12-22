import { createHash } from "node:crypto";
import {
  getDeclaredTools,
  getInitialSystemMessage,
  hasToolRedefinitions,
  renderSystemMessageUpdate,
  type AssistantMessage,
  type ImageContent,
  type Message,
  type Model,
  type SimpleStreamOptions,
  type SystemMessage,
  type TextContent,
  type Tool,
  type ToolResultMessage,
} from "@earendil-works/pi-ai";
import { defaultCatalog } from "./model-catalog.ts";
import type { NativeContentBlock, NativeFrame, NativeMessage } from "./native-types.ts";

export const TOOL_PREFIX = "mcp__pi__";
export const NATIVE_REPLAY_DIAGNOSTIC = "claude-code.native-assistant.v1";
export const NATIVE_TOOL_CHANGES_BETA = "mid-conversation-tool-changes-2026-07-01";

const DEFERRED_TOOL_PLACEHOLDER = {
  name: "__pi_deferred_placeholder__",
  description: "Reserved placeholder. Never available. Never call this.",
  input_schema: { type: "object", properties: {}, required: [] },
  defer_loading: true,
};

export interface NativeSystemInjection {
  /** Insert immediately before this zero-based assistant message, or at the request tail. */
  beforeAssistant: number | null;
  content: Array<Record<string, unknown>>;
}

export interface NativeTranscriptPlan {
  requestTools: Array<Record<string, unknown>>;
  systemInjections: NativeSystemInjection[];
}

interface LegacyReplayCarrier {
  version: 1;
  message: NativeMessage;
  projection: AssistantProjection;
  initialSystemMessages?: unknown[];
}

interface CompactReplayCarrier {
  version: 2;
  contentHash: string;
  directCaller?: true;
  model?: string;
  initialSystemMessages?: unknown[];
}

type ReplayCarrier = LegacyReplayCarrier | CompactReplayCarrier;

interface AssistantProjection {
  text: string;
  toolCalls: Array<{ id: string; name: string; input: Record<string, unknown> }>;
}

function sanitizeSurrogates(text: string): string {
  return text.replace(/[\uD800-\uDFFF]/gu, "\uFFFD");
}

function nativeToolUseId(id: string): string {
  return id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
}

// Use the same short name in the inventory and replay, independent of tool order.
function wireToolName(name: string): string {
  if (/^[A-Za-z0-9_-]{1,50}$/u.test(name)) return name;
  const digest = createHash("sha256").update(name).digest("hex").slice(0, 8);
  return `${name.replace(/[^A-Za-z0-9_-]/gu, "_").slice(0, 41)}_${digest}`;
}

export interface ResolvedToolName {
  piName: string;
  wireName: string;
  known: boolean;
}

/**
 * Map a tool_use name from Claude Code to Pi's declared tool. The model sometimes
 * drops the MCP prefix ("powershell" for "mcp__pi__powershell") or changes case
 * ("Bash"): exact match against the declared wire names first, then a unique
 * case-insensitive match. Unknown names keep Pi's "not found" recovery path so
 * the model can correct itself instead of failing the whole turn.
 */
export function resolveToolName(nativeName: string, piNames: Map<string, string>): ResolvedToolName {
  const prefixed = nativeName.slice(0, TOOL_PREFIX.length).toLowerCase() === TOOL_PREFIX;
  const stripped = prefixed ? nativeName.slice(TOOL_PREFIX.length) : nativeName;
  const exact = piNames.get(stripped);
  if (exact !== undefined) return { piName: exact, wireName: stripped, known: true };
  const folded = stripped.toLowerCase();
  const matches = [...piNames.keys()].filter((name) => name.toLowerCase() === folded);
  if (matches.length === 1) {
    const wireName = matches[0]!;
    return { piName: piNames.get(wireName)!, wireName, known: true };
  }
  const fallback = nativeName.startsWith(TOOL_PREFIX) ? nativeName.slice(TOOL_PREFIX.length) : nativeName;
  return { piName: fallback, wireName: stripped, known: false };
}

/** Rewrite known tool_use names to their declared native form so history replays the name the API was given. */
export function canonicalizeToolUseNames(message: NativeMessage, piNames: Map<string, string>): void {
  for (const block of message.content) {
    if (block.type !== "tool_use") continue;
    const resolved = resolveToolName(block.name, piNames);
    if (resolved.known) block.name = `${TOOL_PREFIX}${resolved.wireName}`;
  }
}

export function prepareMessages(messages: Message[], model: Model<any>): Message[] {
  // Never replay a partial assistant stream. Every complete call must be
  // answered exactly once before the next user or assistant turn.
  const history: Message[] = [];
  let interruption: { index: number; marker: AssistantMessage } | undefined;
  const pending = new Map<string, { id: string; tool: string; timestamp: number }>();
  const flush = () => {
    for (const { id, tool, timestamp } of pending.values()) {
      history.push({
        role: "toolResult", toolCallId: id, toolName: tool, timestamp, isError: true,
        content: [{ type: "text", text: "No result provided" }],
      });
    }
    pending.clear();
  };
  for (const message of messages) {
    if (message.role === "assistant") {
      if (message.stopReason === "aborted") {
        if (history.findLast((entry) => entry.role !== "system")?.role === "user") {
          // Preserve the turn boundary, not the partial text, tool calls or replay carrier.
          interruption = { index: history.length, marker: {
            role: "assistant", provider: model.provider, api: model.api, model: model.id,
            timestamp: message.timestamp, usage: message.usage, stopReason: "stop",
            content: [{ type: "text", text: "[Response interrupted by user.]" }],
          } };
        }
        continue;
      }
      if (message.stopReason === "error" || message.stopReason === "pending") continue;
      interruption = undefined;
      flush();
      const sameModel = message.provider === model.provider && message.api === model.api && message.model === model.id;
      // Reserve original IDs first so a normalized call cannot take a later
      // sibling's valid ID. Result order need not match call order.
      const used = new Set(message.content.flatMap((block) => (block.type === "toolCall" ? [block.id] : [])));
      let suffix = 0;
      const toolCallIds = new Map<string, string>();
      function distinctToolUseId(raw: string): string {
        const mapped = toolCallIds.get(raw);
        if (mapped !== undefined) return mapped;
        const base = nativeToolUseId(raw);
        let id = base;
        while (id !== raw && used.has(id)) {
          const tail = `_${++suffix}`;
          id = base.slice(0, 64 - tail.length) + tail;
        }
        used.add(id);
        toolCallIds.set(raw, id);
        return id;
      }
      const content = message.content.flatMap((block): AssistantMessage["content"] => {
        if (block.type === "toolCall") {
          const id = sameModel ? block.id : distinctToolUseId(block.id);
          pending.set(block.id, { id, tool: block.name, timestamp: message.timestamp });
          if (sameModel) return [block];
          const { thoughtSignature, ...toolCall } = block;
          return [{ ...toolCall, id }];
        }
        if (sameModel) return [block];
        // Unlike visible text, signatures and thinking belong to a single model.
        return block.type === "text" ? [{ type: "text", text: block.text }] : [];
      });
      history.push(sameModel ? message : {
        ...message,
        diagnostics: message.diagnostics?.filter((item) => item.type !== NATIVE_REPLAY_DIAGNOSTIC),
        content,
      });
    } else if (message.role === "toolResult") {
      const call = pending.get(message.toolCallId);
      if (!call) continue;
      pending.delete(message.toolCallId);
      history.push(call.id === message.toolCallId ? message : { ...message, toolCallId: call.id });
    } else {
      if (message.role === "user") {
        if (interruption) history.splice(interruption.index, 0, interruption.marker);
        interruption = undefined;
        flush();
      }
      history.push(message);
    }
  }
  flush();
  return history;
}

function clone<T>(value: T): T {
  return structuredClone(value);
}

function assistantProjection(message: AssistantMessage): AssistantProjection {
  const text = message.content
    .filter((block): block is TextContent => block.type === "text")
    .map((block) => block.text)
    .join("")
    .trim();
  const toolCalls = message.content
    .filter((block) => block.type === "toolCall")
    .map((block) => ({ id: block.id, name: block.name, input: clone(block.arguments) as Record<string, unknown> }));
  return { text, toolCalls };
}

function isReplayCarrier(value: unknown): value is ReplayCarrier {
  if (!value || typeof value !== "object") return false;
  const carrier = value as Partial<ReplayCarrier>;
  if (carrier.version === 1) return Array.isArray(carrier.message?.content) && !!carrier.projection;
  return carrier.version === 2 && typeof carrier.contentHash === "string" &&
    /^[a-f0-9]{64}$/u.test(carrier.contentHash) && (carrier.directCaller === undefined || carrier.directCaller === true);
}

function replayCarrier(message: AssistantMessage): ReplayCarrier | undefined {
  const diagnostic = message.diagnostics?.find((item) => item.type === NATIVE_REPLAY_DIAGNOSTIC);
  const candidate = diagnostic?.details?.carrier;
  return isReplayCarrier(candidate) ? candidate : undefined;
}

export function getInitialSystemMessages(messages: Message[]): unknown[] | undefined {
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (message?.role !== "assistant") continue;
    const value = replayCarrier(message)?.initialSystemMessages;
    if (value) return clone(value);
  }
  return undefined;
}

function projectionsEqual(left: AssistantProjection, right: AssistantProjection): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function imageBlock(block: ImageContent): Record<string, unknown> {
  return {
    type: "image",
    source: { type: "base64", media_type: block.mimeType, data: block.data },
  };
}

function userContent(content: string | (TextContent | ImageContent)[]): unknown[] {
  if (typeof content === "string") return content.trim() ? [{ type: "text", text: sanitizeSurrogates(content) }] : [];
  return content.flatMap((block): unknown[] =>
    block.type === "text" ? (block.text.trim() ? [{ type: "text", text: sanitizeSurrogates(block.text) }] : []) : [imageBlock(block)],
  );
}

function toolResultContent(message: ToolResultMessage): string | unknown[] {
  // Claude Code flattens failed results to text before the relay sees them.
  // Use that form from the start so the canonical content can still align.
  const hasImages = message.content.some((block) => block.type === "image");
  if (message.isError || !hasImages) {
    const text = message.content
      .filter((block): block is TextContent => block.type === "text")
      .map((block) => block.text)
      .join("\n");
    return sanitizeSurrogates(message.isError && !text.trim() ? "Tool returned an error without text" : text);
  }
  return userContent(message.content);
}

function canonicalAssistantContent(message: AssistantMessage): NativeContentBlock[] {
  const blocks: NativeContentBlock[] = [];
  for (const block of message.content) {
    if (block.type === "text" && block.text.trim()) {
      blocks.push({ type: "text", text: sanitizeSurrogates(block.text) });
    } else if (block.type === "thinking" && block.thinkingSignature) {
      if (block.redacted) {
        blocks.push({ type: "redacted_thinking", data: block.thinkingSignature });
      } else {
        blocks.push({
          type: "thinking",
          thinking: sanitizeSurrogates(block.thinking),
          signature: block.thinkingSignature,
        });
      }
    } else if (block.type === "toolCall") {
      blocks.push({
        type: "tool_use",
        id: block.id,
        name: `${TOOL_PREFIX}${wireToolName(block.name)}`,
        input: clone(block.arguments) as Record<string, unknown>,
      });
    }
  }
  return blocks;
}

function withDirectCaller(content: NativeContentBlock[]): NativeContentBlock[] {
  return content.map((block) => block.type === "tool_use" ? { ...block, caller: { type: "direct" } } : block);
}

function replayContentHash(serialized: string): string {
  return createHash("sha256").update(serialized).digest("hex");
}

function assistantContent(message: AssistantMessage): NativeContentBlock[] {
  // Older Claude Code versions emit a placeholder that they themselves drop
  // on replay. Drop it before grouping the user messages on either side.
  if (message.provider === "claude-code" && message.content.length === 1 &&
      message.content[0]?.type === "text" && message.content[0].text.trim() === "(no content)") return [];
  const carrier = replayCarrier(message);
  if (carrier?.version === 2) {
    const canonical = canonicalAssistantContent(message);
    const content = carrier.directCaller ? withDirectCaller(canonical) : canonical;
    if (replayContentHash(JSON.stringify(content)) === carrier.contentHash) return content;
  } else if (carrier && projectionsEqual(assistantProjection(message), carrier.projection)) {
    return clone(carrier.message.content);
  }

  // A changed history must not restore stale signed thinking. For messages
  // produced by this provider without a carrier (for example an old session),
  // canonical signed blocks are still the best available replay.
  if (carrier) {
    return canonicalAssistantContent({
      ...message,
      content: message.content.filter((block) => block.type !== "thinking"),
    });
  }
  return canonicalAssistantContent(message);
}

export function prepareFrames(messages: Message[]): NativeFrame[] {
  const frames: NativeFrame[] = [];

  for (const message of messages) {
    if (message.role === "system") continue;

    let role: "user" | "assistant";
    let blocks: unknown[];

    if (message.role === "user") {
      role = "user";
      blocks = userContent(message.content);
    } else if (message.role === "assistant") {
      role = "assistant";
      blocks = assistantContent(message);
    } else {
      role = "user";
      blocks = [
        {
          type: "tool_result",
          tool_use_id: message.toolCallId,
          content: toolResultContent(message),
          is_error: message.isError,
        },
      ];
    }

    if (blocks.length === 0) continue;
    const previous = frames.at(-1);
    if (role === "user" && previous?.type === "user") {
      const last = previous.message.content.at(-1) as { type?: string } | undefined;
      const first = blocks[0] as { type: string; text?: string };
      if (last?.type === "text" && first.type === "text" && first.text && !/^\s/u.test(first.text)) {
        blocks[0] = { ...first, text: `\n\n${first.text}` };
      }
      previous.message.content.push(...blocks);
    } else {
      const carrier = message.role === "assistant" ? replayCarrier(message) : undefined;
      const capturedModel = carrier?.version === 1 ? carrier.message.model : carrier?.model;
      const model = message.role === "assistant" && message.provider === "claude-code"
        ? (typeof capturedModel === "string" && capturedModel ? capturedModel : (message.responseModel ?? message.model))
        : undefined;
      frames.push({ type: role, message: { role, content: blocks, ...(model ? { model } : {}) } });
    }
  }

  const final = frames.at(-1);
  if (!final || final.type !== "user" || final.message.content.length === 0) {
    throw new Error("Claude Code history must end in a non-empty user or tool-result message");
  }

  for (let index = 0; index < frames.length - 1; index++) {
    if (frames[index]?.type === "user") frames[index]!.shouldQuery = false;
  }
  return frames;
}

function withoutNullVariant(schema: unknown): unknown {
  if (Array.isArray(schema)) return schema.map(withoutNullVariant);
  if (!schema || typeof schema !== "object") return schema;

  const input = schema as Record<string, unknown>;
  const output: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(input)) output[key] = withoutNullVariant(value);

  if (Array.isArray(output.type) && output.type.includes("null")) {
    const remaining = output.type.filter((value) => value !== "null");
    output.type = remaining.length === 1 ? remaining[0] : remaining;
  }

  if (Array.isArray(output.anyOf)) {
    const nonNull = output.anyOf.filter(
      (branch) => !(branch && typeof branch === "object" && (branch as Record<string, unknown>).type === "null"),
    );
    if (nonNull.length === 1 && nonNull.length !== output.anyOf.length) {
      const replacement = nonNull[0];
      delete output.anyOf;
      if (replacement && typeof replacement === "object") Object.assign(output, replacement);
    }
  }
  return output;
}

const ROOT_COMBINATORS = ["anyOf", "oneOf", "allOf"] as const;
/** Bounds recursion through nested combinators and recursive `$defs`. */
const MAX_SCHEMA_DEPTH = 8;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveLocalRef(branch: unknown, root: Record<string, unknown>): unknown {
  if (!isRecord(branch) || typeof branch.$ref !== "string") return branch;
  const match = /^#\/((?:\$defs|definitions))\/([^/]+)$/u.exec(branch.$ref);
  const defs = match ? root[match[1]!] : undefined;
  const target = match && isRecord(defs) ? defs[match[2]!] : undefined;
  return isRecord(target) ? target : branch;
}

/** Name a branch by its parameters, following nested combinators and `$ref`s. */
function branchGroup(branch: unknown, root: Record<string, unknown>, depth = 0): string | null {
  const source = resolveLocalRef(branch, root);
  if (!isRecord(source) || depth > MAX_SCHEMA_DEPTH) return null;
  const { required, properties } = source;
  if (Array.isArray(required) && required.length > 0 && required.every((key) => typeof key === "string")) {
    return required.join(", ");
  }
  const keys = isRecord(properties) ? Object.keys(properties) : [];
  if (keys.length > 0) return keys.join(", ");
  const nested: string[] = [];
  for (const key of ROOT_COMBINATORS) {
    const branches = source[key];
    if (!Array.isArray(branches)) continue;
    for (const item of branches) {
      const group = branchGroup(item, root, depth + 1);
      if (group) nested.push(group);
    }
  }
  return nested.length > 0 ? nested.join(" | ") : null;
}

function combinatorNote(
  combinators: readonly (typeof ROOT_COMBINATORS)[number][],
  branchesOf: (key: string) => unknown[],
  root: Record<string, unknown>,
): string {
  if (!combinators.includes("anyOf") && !combinators.includes("oneOf")) {
    return "Input constraint: all listed parameters apply together (flattened from a JSON Schema allOf).";
  }
  const key = combinators.includes("oneOf") ? "oneOf" : "anyOf";
  const rule =
    key === "oneOf"
      ? "Provide parameters for exactly one of"
      : "Provide parameters for at least one of";
  const groups = [...new Set(branchesOf(key).map((branch) => branchGroup(branch, root)).filter((group) => group !== null))];
  if (groups.length === 0) {
    return `Input constraint: ${rule} the documented parameter groups (flattened from a JSON Schema ${key}).`;
  }
  return `Input constraint: ${rule}: ${groups.map((group) => `(${group})`).join(" or ")}.`;
}

/**
 * Claude Code drops tools whose root schema has anyOf/oneOf/allOf. Flatten
 * those branches into one object schema the way Claude Code's own normalizer
 * does, and return a note we append to the description so the model still sees
 * the constraint. Nested combinators stay intact.
 */
function flattenRootCombinators(schema: Record<string, unknown>): {
  schema: Record<string, unknown>;
  note?: string;
} {
  const combinators = ROOT_COMBINATORS.filter((key) => key in schema);
  if (combinators.length === 0) return { schema };

  const { anyOf: _anyOf, oneOf: _oneOf, allOf: _allOf, ...rest } = schema;
  const branchesOf = (key: string) => {
    const branches = schema[key];
    return Array.isArray(branches)
      ? branches.map((branch) => resolveLocalRef(branch, schema))
      : [];
  };
  const properties: Record<string, unknown> = {};
  const required: string[] = [];
  const visited = new Set<unknown>();

  /**
   * Collect every parameter a branch can carry. A branch is often itself a
   * combinator, or a `$ref` to a definition that wraps one, so this recurses
   * instead of reading only the branch's own `properties`: reading one level
   * dropped those parameters from the declared schema while the note still
   * promised them.
   *
   * `conjunctive` separates `allOf` (every branch applies, so its `required`
   * holds) from `anyOf`/`oneOf` (one branch is chosen, so only parameters are
   * shareable).
   */
  const harvest = (source: unknown, conjunctive: boolean, depth = 0): void => {
    const branch = resolveLocalRef(source, schema);
    if (!isRecord(branch) || depth > MAX_SCHEMA_DEPTH || visited.has(branch)) return;
    visited.add(branch);
    if (isRecord(branch.properties)) {
      for (const [key, value] of Object.entries(branch.properties)) {
        if (!(key in properties)) properties[key] = value;
      }
    }
    if (conjunctive && Array.isArray(branch.required)) {
      for (const key of branch.required) {
        if (typeof key === "string" && !required.includes(key)) required.push(key);
      }
    }
    for (const key of ROOT_COMBINATORS) {
      const branches = branch[key];
      if (!Array.isArray(branches)) continue;
      for (const nested of branches) harvest(nested, conjunctive && key === "allOf", depth + 1);
    }
  };

  harvest(schema, true);

  const flat: Record<string, unknown> = { ...rest, type: "object", properties };
  if (required.length > 0) flat.required = required;
  else delete flat.required;
  return { schema: flat, note: combinatorNote(combinators, branchesOf, schema) };
}

export function normalizeToolSchema(schema: unknown): {
  schema: Record<string, unknown>;
  note?: string;
} {
  const normalized = withoutNullVariant(schema) as Record<string, unknown>;
  const { schema: flattened, note } = flattenRootCombinators(normalized);
  const output = { ...flattened };
  if (!output.type) output.type = "object";
  if (
    output.type === "object" &&
    (!output.properties || typeof output.properties !== "object" || Array.isArray(output.properties))
  ) {
    output.properties = {};
  }
  return { schema: output, ...(note ? { note } : {}) };
}

export function normalizeInputSchema(schema: unknown): Record<string, unknown> {
  return normalizeToolSchema(schema).schema;
}

export interface ToolManifestEntry {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export function prepareTools(tools: Tool[]): {
  manifest: ToolManifestEntry[];
  nativeTools: Array<Record<string, unknown>>;
  /** Claude Code wire name (without `TOOL_PREFIX`) to the Pi tool name. */
  piNames: Map<string, string>;
} {
  const piNames = new Map<string, string>();
  const manifest: ToolManifestEntry[] = [];
  const nativeTools: Array<Record<string, unknown>> = [];

  for (const tool of tools) {
    const wireName = wireToolName(tool.name);
    if (piNames.has(wireName)) throw new Error(`Duplicate Claude Code tool name: ${wireName}`);
    piNames.set(wireName, tool.name);
    const { schema, note } = normalizeToolSchema(tool.parameters);
    const description = [note, tool.description].filter(Boolean).join("\n\n");
    manifest.push({ name: wireName, description, inputSchema: schema });
    nativeTools.push({
      name: `${TOOL_PREFIX}${wireName}`,
      description,
      input_schema: schema,
    });
  }
  return { manifest, nativeTools, piNames };
}

function nativeSystemBlocks(message: SystemMessage): Array<Record<string, unknown>> {
  const blocks: Array<Record<string, unknown>> = [];
  const text = renderSystemMessageUpdate(message);
  if (text) blocks.push({ type: "text", text: sanitizeSurrogates(text) });
  for (const tool of message.toolsRemoved ?? []) {
    blocks.push({
      type: "tool_removal",
      tool: { type: "tool_reference", name: `${TOOL_PREFIX}${wireToolName(tool.name)}` },
    });
  }
  for (const tool of message.toolsAdded ?? []) {
    blocks.push({
      type: "tool_addition",
      tool: { type: "tool_reference", name: `${TOOL_PREFIX}${wireToolName(tool.name)}` },
    });
  }
  return blocks;
}

/**
 * Build Anthropic's cache-preserving native representation of transcript tool changes.
 * The placeholder keeps deferred-tool prompt scaffolding stable from the first request.
 */
export function prepareNativeTranscript(
  messages: Message[],
  supported: boolean,
): NativeTranscriptPlan | undefined {
  const initial = getInitialSystemMessage(messages);
  const initialTools = initial?.toolsAdded ?? [];
  if (!supported || initialTools.length === 0 || hasToolRedefinitions(messages)) return undefined;

  const declared = getDeclaredTools(messages);
  const prepared = prepareTools(declared);
  // Keyed by Pi name: tool changes and replayed calls carry Pi names, while the
  // wire name may be an alias.
  const nativeByName = new Map(declared.map((tool, index) => [tool.name, prepared.nativeTools[index]!]));
  const initialNames = new Set(initialTools.map((tool) => tool.name));
  const initialNative = initialTools.map((tool) => structuredClone(nativeByName.get(tool.name)!));
  initialNative.at(-1)!.cache_control = { type: "ephemeral", ttl: "1h" };
  const laterNative = declared
    .filter((tool) => !initialNames.has(tool.name))
    .map((tool) => ({ ...structuredClone(nativeByName.get(tool.name)!), defer_loading: true }));

  const systemInjections: NativeSystemInjection[] = [];
  let pending: Array<Array<Record<string, unknown>>> = [];
  let assistantOrdinal = 0;
  const flush = (beforeAssistant: number | null) => {
    for (const content of pending) systemInjections.push({ beforeAssistant, content });
    pending = [];
  };

  for (let index = 1; index < messages.length; index++) {
    const message = messages[index]!;
    if (message.role === "system") {
      const blocks = nativeSystemBlocks(message);
      if (blocks.length) pending.push(blocks);
    } else if (message.role === "assistant" && assistantContent(message).length > 0) {
      flush(assistantOrdinal);
      assistantOrdinal += 1;
    }
  }
  flush(null);

  return {
    requestTools: [...initialNative, structuredClone(DEFERRED_TOOL_PLACEHOLDER), ...laterNative],
    systemInjections,
  };
}

export function buildExtraBody(
  modelId: string,
  nativeTools: Array<Record<string, unknown>>,
  options?: SimpleStreamOptions,
  catalog = defaultCatalog,
): Record<string, unknown> {
  const body: Record<string, unknown> = { tools: nativeTools };
  if (options?.maxTokens !== undefined) body.max_tokens = options.maxTokens;

  if (options?.reasoning) {
    if (catalog.supportsAdaptiveThinking(modelId)) body.thinking = { type: "adaptive", display: "summarized" };
    body.output_config = {
      effort: options.reasoning === "minimal" ? "low" : options.reasoning,
    };
  } else if (!catalog.supportsDisabledThinking(modelId)) {
    // Models such as Opus 5.5 reject `disabled`; use the lowest adaptive effort instead.
    body.thinking = { type: "adaptive" };
    body.output_config = { effort: "low" };
  } else {
    body.thinking = { type: "disabled" };
    // Native clear-thinking edits are invalid when thinking is disabled.
    body.context_management = { edits: [] };
  }
  return body;
}

export function makeReplayDiagnostic(
  message: NativeMessage,
  output: AssistantMessage,
  initialSystemMessages?: unknown[],
) {
  const canonical = canonicalAssistantContent(output);
  const serialized = JSON.stringify(message.content);
  const plain = JSON.stringify(canonical) === serialized;
  const directCaller = !plain && JSON.stringify(withDirectCaller(canonical)) === serialized;
  const snapshot = initialSystemMessages ? { initialSystemMessages: clone(initialSystemMessages) } : {};
  // Use only exact wire representations. Unknown fields, byte/order changes,
  // and mixed caller variants retain the full native data in the v1 carrier.
  const carrier: ReplayCarrier = plain || directCaller
    ? {
        version: 2,
        contentHash: replayContentHash(serialized),
        ...(directCaller ? { directCaller: true } : {}),
        ...(typeof message.model === "string" ? { model: message.model } : {}),
        ...snapshot,
      }
    : { version: 1, message: clone(message), projection: assistantProjection(output), ...snapshot };
  return { type: NATIVE_REPLAY_DIAGNOSTIC, timestamp: Date.now(), details: { carrier } };
}
