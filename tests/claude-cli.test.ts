import assert from "node:assert/strict";
import * as http from "node:http";
import { chmod, mkdtemp, readdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { isRetryableAssistantError, type AssistantMessage, type Message } from "@earendil-works/pi-ai";
import {
  CLAUDE_PROCESS_IDLE_MS,
  cachedClaudeProcessCount,
  deadCachedSessions,
  claudeProcessRemainingLifetime,
  closeClaudeProcesses,
  discoverClaudeModels,
  getClaudeStatus,
  pendingSpawnCount,
  rewriteInitialRequest,
  runClaudeRequest,
} from "../src/claude-cli.ts";
import type { NativeFrame } from "../src/native-types.ts";
import { createClaudeCodeProvider } from "../src/provider.ts";
import { prepareFrames } from "../src/transcript.ts";
import { requestTrace } from "../src/trace.ts";

type Block = Record<string, unknown>;
type WireMessage = { role: string; content: unknown };

const text = (value: string): Block => ({ type: "text", text: value });
const memory = "<system-reminder>[MEMORY.md contents]</system-reminder>";
const account = "<system-reminder># userEmail\nuser@example.com</system-reminder>";

/** Canonical frames for the non-system messages of a wire request without reminders. */
function framesFor(messages: WireMessage[]): NativeFrame[] {
  return messages
    .filter((message) => message.role !== "system")
    .map((message) => ({
      type: message.role as "user" | "assistant",
      message: { role: message.role as "user" | "assistant", content: structuredClone(message.content) as unknown[] },
    }));
}

function rewrite(
  wire: WireMessage[],
  frames: NativeFrame[],
  initialSystemMessages?: unknown[],
  injections?: Parameters<typeof rewriteInitialRequest>[3],
): WireMessage[] {
  const body = Buffer.from(JSON.stringify({ messages: wire }));
  return (JSON.parse(rewriteInitialRequest(body, frames, initialSystemMessages, injections).toString("utf8")) as {
    messages: WireMessage[];
  }).messages;
}

const withoutMarkers = (value: unknown): unknown => JSON.parse(JSON.stringify(value, (key, child) => (key === "cache_control" ? undefined : child)));

test("does not introduce a captured system role into a plain Haiku follow-up", () => {
  // The role is what Haiku rejects, so it is what this rule must not bring back.
  const wire = [
    { role: "user", content: [text("remember jade")] },
    { role: "assistant", content: [text("ready")] },
    { role: "user", content: [text("recall the marker")] },
  ];
  const captured = [{ role: "system", content: [text("environment reminder")] }];
  const rewritten = rewrite(wire, framesFor(wire), captured);
  assert.deepEqual(rewritten.map((message) => message.role), ["user", "assistant", "user"]);
  assert.deepEqual(withoutMarkers(rewritten), withoutMarkers(wire));
});

test("leaves Claude Code's cache layout alone when it does not restore the capture", () => {
  // A deliberate coupling, not an oversight: the previous-query marker exists to
  // align the replay with a restored prefix. With the capture withheld there is no
  // restored prefix to align, so the body keeps the layout Claude Code sent and
  // still caches on its own markers. The alternative, marking a prefix we did not
  // build, is unmeasured and would move the cache of the model this rule protects.
  const wire = [
    { role: "user", content: [text("remember jade")] },
    { role: "assistant", content: [text("ready")] },
    { role: "user", content: [text("recall the marker")] },
  ];
  const captured = [{ role: "system", content: [text("environment reminder")] }];
  assert.deepEqual(rewrite(wire, framesFor(wire), captured), wire);
});

test("restores the capture on the native path, which introduces the system role itself", () => {
  // The other half of that rule: when Pi plans native system injections, the role
  // is in the request regardless, so the capture has to come back or the cache
  // prefix shifts. Without this the rule reads as "only restore when the body
  // already has the role", which silently drops the capture on default/opus.
  const wire = [
    { role: "user", content: [text("remember jade")] },
    { role: "assistant", content: [text("ready")] },
    { role: "user", content: [text("recall the marker")] },
  ];
  const captured = [{ role: "system", content: [text("environment reminder")] }];
  const injections = [{ beforeAssistant: null, content: [text("base is available")] }];
  const rewritten = rewrite(wire, framesFor(wire), captured, injections);
  assert.deepEqual(rewritten[1], captured[0]);
  assert.deepEqual(withoutMarkers(rewritten.at(-1)), withoutMarkers({ role: "system", content: injections[0]!.content }));
});

test("warm Claude processes stay for the one-hour prompt-cache window", () => {
  assert.equal(CLAUDE_PROCESS_IDLE_MS, 60 * 60 * 1_000);
  assert.equal(claudeProcessRemainingLifetime(1_000, 1_000), CLAUDE_PROCESS_IDLE_MS);
  assert.equal(claudeProcessRemainingLifetime(1_000, 1_000 + 59 * 60_000), 60_000);
  assert.equal(claudeProcessRemainingLifetime(1_000, 1_000 + CLAUDE_PROCESS_IDLE_MS), 0);
});

test("stabilizes Claude Code's native replay reminders and cache breakpoint", () => {
  const initialSystemMessages = [
    {
      role: "system",
      content: [
        {
          type: "text",
          text: "environment reminder\ndate reminder",
          cache_control: { type: "ephemeral", ttl: "1h" },
        },
      ],
    },
  ];
  const canonical = [
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [text("first reply")] },
    { role: "user", content: [text("follow up")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "old result" }] },
    { role: "assistant", content: [{ type: "tool_use", id: "t2", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t2", content: "current result" }] },
  ];
  const current = [
    { role: "user", content: [text("changed reminder"), text("inspect")] },
    { role: "system", content: "environment reminder" },
    { role: "assistant", content: [text("first reply")] },
    { role: "user", content: [text(account), text("follow up")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "old result" }] },
    { role: "assistant", content: [{ type: "tool_use", id: "t2", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t2", content: `current result\n${account}` }] },
    {
      role: "system",
      content: [{ type: "text", text: "date reminder", cache_control: { type: "ephemeral", ttl: "1h" } }],
    },
  ];

  const rewritten = rewrite(current, framesFor(canonical), initialSystemMessages);
  assert.equal(rewritten.length, 8);
  assert.equal(((rewritten[1]?.content as Block[])[0]?.text as string), "environment reminder\ndate reminder");
  assert.equal((rewritten[1]?.content as Block[])[0]?.cache_control, undefined);
  assert.deepEqual(
    withoutMarkers(rewritten.filter((message) => message.role !== "system")),
    withoutMarkers(canonical),
  );
  assert.deepEqual((rewritten[5]?.content as Block[]).at(-1)?.cache_control, { type: "ephemeral", ttl: "1h" });
  assert.deepEqual((rewritten.at(-1)?.content as Block[]).at(-1)?.cache_control, { type: "ephemeral", ttl: "1h" });
});

test("keeps the prefix stable when the date reminder sits mid-history", () => {
  const environment = { role: "system", content: "environment reminder\nToday's date is 2026-11-08." };
  const date = { role: "system", content: "Today's date is 2026-11-08." };
  const inspect = { role: "user", content: [text("inspect")] };
  const call = { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] };
  const result = { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "result" }] };
  const reply = { role: "assistant", content: [text("done")] };
  const thanks = { role: "user", content: [text("thanks")] };
  const ok = { role: "assistant", content: [text("ok")] };
  const next = { role: "user", content: [text("next")] };

  // Claude Code appended the date after the tool result, and the process kept it there.
  const first = rewrite(
    [inspect, environment, call, result, date, reply, thanks],
    framesFor([inspect, call, result, reply, thanks]),
    [environment],
  );
  // A later fresh replay of the same history has no date at that position.
  const second = rewrite(
    [inspect, environment, call, result, reply, thanks, ok, next],
    framesFor([inspect, call, result, reply, thanks, ok, next]),
    [environment],
  );

  assert.deepEqual(withoutMarkers(second.slice(0, first.length)), withoutMarkers(first));
});

test("drops a repeated date reminder without captured system messages", () => {
  const canonical = [
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "result" }] },
    { role: "assistant", content: [text("done")] },
  ];
  const wire = [
    canonical[0]!,
    { role: "system", content: "environment reminder\nToday's date is 2026-11-08." },
    canonical[1]!,
    canonical[2]!,
    { role: "system", content: "Today's date is 2026-11-08." },
    canonical[3]!,
  ];
  const rewritten = rewrite(wire, framesFor(canonical));
  assert.deepEqual(
    rewritten.map((message) => message.role),
    ["user", "system", "assistant", "user", "assistant"],
  );
});

test("moves a new date reminder to the end so warm and fresh turns share a prefix", () => {
  const environment = { role: "system", content: "environment reminder\nToday's date is 2026-11-25." };
  const date = { role: "system", content: "Today's date is 2026-11-26." };
  const first = { role: "user", content: [text("first")] };
  const answer = { role: "assistant", content: [text("answer")] };
  const second = { role: "user", content: [text("second")] };
  const reply = { role: "assistant", content: [text("reply")] };
  const third = { role: "user", content: [text("third")] };
  const history = [first, answer, second, reply, third];

  // The first turn after midnight: Claude Code appends the new date.
  const before = rewrite([first, environment, answer, second, date], framesFor([first, answer, second]), [environment]);
  // A warm process keeps the reminder where that turn ended; a fresh one appends it again.
  const warm = rewrite([first, environment, answer, second, date, reply, third], framesFor(history), [environment]);
  const fresh = rewrite([first, environment, answer, second, reply, third, date], framesFor(history), [environment]);

  assert.deepEqual(warm, fresh);
  assert.deepEqual(withoutMarkers(warm.at(-1)), date);
  assert.deepEqual(withoutMarkers(warm.slice(0, before.length - 1)), withoutMarkers(before.slice(0, -1)));

  // The previous turn cached up to its last user message, which this turn marks too.
  const marked = (messages: WireMessage[]) =>
    messages.flatMap((message, index) =>
      Array.isArray(message.content) && message.content.some((block: Block) => block.cache_control) ? [index] : [],
    );
  assert.deepEqual(marked(before), [3]);
  assert.deepEqual(marked(warm), [3, 5]);
});

test("keeps only the newest date reminder and the rest of its system message", () => {
  const environment = { role: "system", content: "environment reminder\nToday's date is 2026-11-25." };
  const canonical = [
    { role: "user", content: [text("first")] },
    { role: "assistant", content: [text("answer")] },
    { role: "user", content: [text("second")] },
    { role: "assistant", content: [text("reply")] },
    { role: "user", content: [text("third")] },
  ];
  const wire = [
    canonical[0]!,
    environment,
    canonical[1]!,
    canonical[2]!,
    { role: "system", content: [text("Today's date is 2026-11-26."), text("parallel tool nudge")] },
    canonical[3]!,
    canonical[4]!,
    { role: "system", content: "Today's date is 2026-11-27." },
  ];

  assert.deepEqual(withoutMarkers(rewrite(wire, framesFor(canonical), [environment])), [
    canonical[0],
    environment,
    canonical[1],
    canonical[2],
    { role: "system", content: [text("parallel tool nudge")] },
    canonical[3],
    canonical[4],
    { role: "system", content: "Today's date is 2026-11-27." },
  ]);
});

test("strips reminders when the first user message carries none (issue #27)", () => {
  const canonical = [
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [text("first reply")] },
    { role: "user", content: [text("follow up")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "result" }] },
  ];
  const wire = [
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [text("first reply")] },
    { role: "user", content: [text(memory), text(account), text("follow up")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: `result\n${memory}${account}` }] },
  ];
  // No captured system messages: stripping must not depend on them.
  assert.deepEqual(rewrite(wire, framesFor(canonical)), canonical);
  assert.deepEqual(
    withoutMarkers(
      rewrite(wire, framesFor(canonical), [{ role: "system", content: "environment reminder" }]).filter(
        (message) => message.role !== "system",
      ),
    ),
    canonical,
  );
});

test("accepts a string first user message from a slash-like prompt", () => {
  const prompt = "/tmp/photo.jpg what is this?";
  const canonical = [
    { role: "user", content: [text(prompt)] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "result" }] },
  ];
  const wire = [{ role: "user", content: prompt }, ...canonical.slice(1)];
  assert.deepEqual(withoutMarkers(rewrite(wire, framesFor(canonical))), canonical);
});

test("strips reminder tails from tool results whatever their separator or subset", () => {
  const canonicalResult = { type: "tool_result", tool_use_id: "t1", content: "result" };
  const frames = framesFor([
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [canonicalResult] },
  ]);
  for (const tail of [
    `\n${memory}\n${account}`,
    `\n\n${memory}\n\n${account}`,
    `\n\n${account}`,
    `\n${account}`,
    account,
  ]) {
    const rewritten = rewrite(
      [
        { role: "user", content: [text("inspect")] },
        { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: `result${tail}` }] },
      ],
      frames,
    );
    assert.deepEqual((rewritten[2]?.content as Block[])[0]?.content, "result", JSON.stringify(tail));
  }
});

test("strips reminder blocks from text-array tool results and keeps Claude Code's images", () => {
  const image = { type: "image", source: { type: "base64", media_type: "image/png", data: "original" } };
  const resized = { type: "image", source: { type: "base64", media_type: "image/png", data: "resized" } };
  const note = text("[Image: original 4000x4000, displayed at 2000x2000. Multiply coordinates by 2.00 to map to original image.]");
  const frames = framesFor([
    { role: "user", content: [text("look"), image] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [text("result"), image] }] },
  ]);
  const rewritten = rewrite(
    [
      { role: "user", content: [text(memory), text("look"), resized, note] },
      { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "t1", content: [text("result"), image, text(`\n${account}`)] },
          text(memory),
        ],
      },
    ],
    frames,
  );
  assert.deepEqual(rewritten[0]?.content, [text("look"), resized, note]);
  assert.deepEqual(rewritten[2]?.content, [
    { type: "tool_result", tool_use_id: "t1", content: [text("result"), image] },
  ]);
});

test("keeps replaying a long session after Claude Code removes its oldest images", () => {
  // Claude Code caps the images in one request. Past the cap it removes the
  // oldest ones itself, so the request no longer holds every image Pi sent.
  const removed =
    "[media removed: request limit. You have already seen this, and what you concluded from it still stands. " +
    "It made room for newer images and documents. Re-reading pushes out others and re-sends everything, so don't re-read them all.]";
  const image = (data: string): Block => ({ type: "image", source: { type: "base64", media_type: "image/png", data } });
  const toolUse = (id: string): WireMessage => ({
    role: "assistant",
    content: [{ type: "tool_use", id, name: "read", input: {} }],
  });
  const frames = framesFor([
    { role: "user", content: [image("pasted-old"), text("compare these"), image("pasted-new")] },
    toolUse("t1"),
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [text("old screenshot"), image("old")] }] },
    toolUse("t2"),
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t2", content: [text("new screenshot"), image("new")] }] },
  ]);

  const rewritten = rewrite(
    [
      // A removed image in the user's own message leaves nothing behind.
      { role: "user", content: [text(memory), text("compare these"), image("pasted-new")] },
      toolUse("t1"),
      // Inside a tool result, a note takes the removed image's place.
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [text("old screenshot"), text(removed)] }] },
      toolUse("t2"),
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t2", content: [text("new screenshot"), image("new")] }] },
    ],
    frames,
  );

  // The removal is Claude Code's call: sending the image back would only hit
  // the same limit, so the request goes out as Claude Code trimmed it.
  assert.deepEqual(rewritten[0]?.content, [text("compare these"), image("pasted-new")]);
  assert.deepEqual(rewritten[2]?.content, [
    { type: "tool_result", tool_use_id: "t1", content: [text("old screenshot"), text(removed)] },
  ]);
  // Images that still fit are untouched.
  assert.deepEqual(rewritten[4]?.content, [
    { type: "tool_result", tool_use_id: "t2", content: [text("new screenshot"), image("new")] },
  ]);
});

test("keeps Pi's own image scale note exactly once in a tool result", () => {
  const image = { type: "image", source: { type: "base64", media_type: "image/jpeg", data: "resized" } };
  const note = text("[Image: original 2400x1784, displayed at 2000x1487. Multiply coordinates by 1.20 to map to original image.]");
  const result = [text("Script completed\nOutput:\n"), text("[Image saved to /tmp/shot.jpg (image/jpeg, 57.1KB)]"), image, note, text("<console_output>done</console_output>")];
  const canonical = [
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: result }] },
  ];
  const withReminder = structuredClone(canonical);
  ((withReminder[2]!.content as Block[])[0]!.content as Block[]).push(text(`\n${account}`));
  for (const wire of [structuredClone(canonical), withReminder]) {
    const rewritten = rewrite(wire, framesFor(canonical));
    assert.deepEqual(withoutMarkers(rewritten), canonical);
    const content = (rewritten[2]?.content as Block[])[0]?.content as Block[];
    assert.equal(content.filter((block) => block.text === note.text).length, 1);
  }
});

test("keeps user-authored reminder-like text and ordinary output unchanged", () => {
  const canonical = [
    { role: "user", content: [text("<system-reminder>mine</system-reminder>"), text("inspect")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    {
      role: "user",
      content: [
        { type: "tool_result", tool_use_id: "t1", content: `file says\n${account}`, is_error: false },
        text("<system-reminder>also mine</system-reminder>"),
      ],
    },
  ];
  const wire = structuredClone(canonical);
  (wire[2]!.content as Block[])[0]!.content = `file says\n${account}\n${memory}`;
  assert.deepEqual(rewrite(wire, framesFor(canonical)), canonical);
  assert.deepEqual(rewrite(structuredClone(canonical), framesFor(canonical)), canonical);
});

test("moves a breakpoint on a dropped reminder to the canonical tail", () => {
  const marker = { type: "ephemeral" };
  const rewritten = rewrite(
    [{ role: "user", content: [text("inspect"), { ...text(memory), cache_control: marker }] }],
    framesFor([{ role: "user", content: [text("inspect")] }]),
  );
  assert.deepEqual(rewritten[0]?.content, [{ ...text("inspect"), cache_control: marker }]);
});

test("refuses requests that do not line up with Pi's history", () => {
  const frames = framesFor([
    { role: "user", content: [text("inspect")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "result" }] },
  ]);
  assert.throws(() => rewrite([{ role: "user", content: [text("inspect")] }], frames), /1 user messages where Pi's history has 2/);
  assert.throws(
    () =>
      rewrite(
        [
          { role: "user", content: [text("inspect")] },
          { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] },
          { role: "user", content: [{ type: "tool_result", tool_use_id: "other", content: "result" }] },
        ],
        frames,
      ),
    /lost a tool_result block in user message 1/,
  );
});

test("accepts a request from which Claude Code dropped blank user text", () => {
  // An extension notification, then the empty user message that woke the agent.
  const frames = prepareFrames([
    { role: "user", content: [{ type: "text", text: "process exited" }], timestamp: 1 },
    { role: "user", content: [{ type: "text", text: "" }], timestamp: 1 },
  ]);
  const wire = [{ role: "user", content: [text("process exited")] }];
  assert.deepEqual(rewrite(wire, frames), wire);
});

test("injects native system history at assistant boundaries", () => {
  const body = {
    system: [
      { type: "text", text: "identity", cache_control: { type: "ephemeral", ttl: "1h" } },
      { type: "text", text: "prompt", cache_control: { type: "ephemeral", ttl: "1h" } },
    ],
    messages: [
      { role: "user", content: [{ type: "text", text: "first" }] },
      { role: "system", content: [{ type: "text", text: "environment" }] },
      { role: "assistant", content: [{ type: "text", text: "answer" }] },
      { role: "user", content: [{ type: "text", text: "second" }] },
      { role: "system", content: [{ type: "text", text: "token reminder" }] },
    ],
  };
  const rewritten = JSON.parse(
    rewriteInitialRequest(Buffer.from(JSON.stringify(body)), framesFor(body.messages), undefined, [
      {
        beforeAssistant: 0,
        content: [{ type: "tool_addition", tool: { type: "tool_reference", name: "mcp__pi__beta" } }],
      },
      {
        beforeAssistant: null,
        content: [{ type: "tool_removal", tool: { type: "tool_reference", name: "mcp__pi__alpha" } }],
      },
    ]).toString("utf8"),
  ) as typeof body;

  assert.deepEqual(rewritten.messages.map((message) => message.role), [
    "user",
    "system",
    "system",
    "assistant",
    "user",
    "system",
    "system",
  ]);
  assert.equal(
    ((rewritten.messages[2]?.content as Array<Record<string, unknown>>)[0] as Record<string, unknown>).type,
    "tool_addition",
  );
  assert.equal(
    ((rewritten.messages.at(-1)?.content as Array<Record<string, unknown>>)[0] as Record<string, unknown>).type,
    "tool_removal",
  );
  assert.equal((rewritten.system[0] as Record<string, unknown>).cache_control, undefined);
  assert.deepEqual((rewritten.system[1] as Record<string, unknown>).cache_control, {
    type: "ephemeral",
    ttl: "1h",
  });
  assert.deepEqual(
    (rewritten.messages[4]?.content as Array<Record<string, unknown>>).at(-1)?.cache_control,
    { type: "ephemeral", ttl: "1h" },
  );
  assert.equal(
    (rewritten.messages.at(-1)?.content as Array<Record<string, unknown>>).at(-1)?.cache_control,
    undefined,
  );
});

test("keeps one breakpoint in a pre-marked multi-block final message (issue #10)", () => {
  // Shape Claude Code sends for Fable after a tool result: a trailing system
  // message whose first block is already marked.
  const marker = { type: "ephemeral", ttl: "1h" };
  const body = {
    system: [
      { type: "text", text: "billing" },
      { type: "text", text: "identity", cache_control: marker },
      { type: "text", text: "prompt", cache_control: marker },
    ],
    tools: [{ name: "mcp__pi__bash", input_schema: { type: "object" }, cache_control: marker }],
    messages: [
      { role: "user", content: [{ type: "text", text: "run it" }] },
      { role: "system", content: "environment" },
      { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "mcp__pi__bash", input: {} }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "hi" }] },
      {
        role: "system",
        content: [
          { type: "text", text: "date reminder", cache_control: marker },
          { type: "text", text: "parallel tool nudge" },
        ],
      },
    ],
  };
  const rewritten = JSON.parse(
    rewriteInitialRequest(
      Buffer.from(JSON.stringify(body)),
      framesFor(body.messages),
      [{ role: "system", content: [{ type: "text", text: "environment", cache_control: marker }] }],
      [],
    ).toString("utf8"),
  );
  const count = (value: unknown): number =>
    Array.isArray(value)
      ? value.reduce((sum: number, child) => sum + count(child), 0)
      : value && typeof value === "object"
        ? Object.entries(value).reduce(
            (sum: number, [key, child]) => sum + (key === "cache_control" ? 1 : count(child)),
            0,
          )
        : 0;
  assert.ok(count(rewritten) <= 4, `found ${count(rewritten)} cache_control markers`);
  const trailing = rewritten.messages.at(-1).content as Array<Record<string, unknown>>;
  assert.deepEqual(
    trailing.map((block) => block.cache_control),
    [undefined, undefined],
  );
  assert.deepEqual((rewritten.messages[3].content as Array<Record<string, unknown>>).at(-1)?.cache_control, marker);
});

test("trims an over-limit request without spending the tool-schema breakpoint", () => {
  // Claude Code marks its own system blocks, so tools + system + two message
  // boundaries can arrive with five markers. The one to drop is the older
  // system block, not the tool schemas whose miss invalidates everything after.
  const marker = { type: "ephemeral", ttl: "1h" };
  const body = {
    tools: [{ name: "mcp__pi__bash", input_schema: { type: "object" }, cache_control: marker }],
    system: [
      { type: "text", text: "identity", cache_control: marker },
      { type: "text", text: "prompt", cache_control: marker },
    ],
    messages: [
      { role: "user", content: [{ type: "text", text: "first", cache_control: marker }] },
      { role: "assistant", content: [{ type: "text", text: "answer" }] },
      { role: "user", content: [{ type: "text", text: "second", cache_control: marker }] },
    ],
  };
  const rewritten = JSON.parse(
    rewriteInitialRequest(Buffer.from(JSON.stringify(body)), framesFor(body.messages), undefined, undefined).toString("utf8"),
  ) as typeof body;
  assert.deepEqual(rewritten.tools[0]?.cache_control, marker);
  assert.equal(rewritten.system[0]?.cache_control, undefined);
  assert.deepEqual(rewritten.system[1]?.cache_control, marker);
  assert.deepEqual((rewritten.messages[2]?.content as Block[])[0]?.cache_control, marker);
});

test("keeps four breakpoints when a system update follows Claude Code's marked user message", () => {
  // Seen live 2026-11-07: Pi's mid-session "Updated system prompt section" arrives as a
  // trailing system message after the newest user message, which Claude Code had
  // already marked. That marker plus the final and previous-query markers made five
  // ("A maximum of 4 blocks with cache_control may be provided. Found 5.").
  const marker = { type: "ephemeral", ttl: "1h" };
  const body = {
    system: [
      { type: "text", text: "billing" },
      { type: "text", text: "identity", cache_control: marker },
      { type: "text", text: "prompt", cache_control: marker },
    ],
    tools: [{ name: "mcp__pi__bash", input_schema: { type: "object" }, cache_control: marker }],
    messages: [
      { role: "user", content: [{ type: "text", text: "one" }] },
      { role: "system", content: [{ type: "text", text: "environment" }] },
      { role: "assistant", content: [{ type: "text", text: "a1" }] },
      { role: "user", content: [{ type: "text", text: "two" }] },
      { role: "assistant", content: [{ type: "text", text: "a2" }] },
      { role: "user", content: [{ type: "text", text: "three", cache_control: marker }] },
      { role: "system", content: [{ type: "text", text: "Updated system prompt section" }] },
    ],
  };
  const rewritten = JSON.parse(
    rewriteInitialRequest(
      Buffer.from(JSON.stringify(body)),
      framesFor(body.messages),
      [{ role: "system", content: [{ type: "text", text: "environment", cache_control: marker }] }],
      [{ beforeAssistant: null, content: [{ type: "text", text: "Updated system prompt section" }] }],
    ).toString("utf8"),
  );
  const count = (value: unknown): number =>
    Array.isArray(value)
      ? value.reduce((sum: number, child) => sum + count(child), 0)
      : value && typeof value === "object"
        ? Object.entries(value).reduce(
            (sum: number, [key, child]) => sum + (key === "cache_control" ? 1 : count(child)),
            0,
          )
        : 0;
  assert.equal(count(rewritten), 4);
  // The previous query ("two") and the final message keep the conversation markers.
  const messages = rewritten.messages as Array<{ role: string; content: unknown }>;
  const marked = messages.flatMap((message, index) => (count(message.content) ? [index] : []));
  // #35: the final breakpoint sits on the newest non-system message ("three").
  assert.deepEqual(marked, [messages.findIndex((message) => contentHas(message, "two")), messages.findIndex((message) => contentHas(message, "three"))]);
});

function contentHas(message: { content: unknown }, text: string): boolean {
  return Array.isArray(message.content) && message.content.some((block) => (block as Block).text === text);
}

const userFrame = (text: string) => ({
  type: "user" as const,
  message: { role: "user" as const, content: [{ type: "text", text }] },
});

for (const key of [
  "ANTHROPIC_AUTH_TOKEN",
  "ANTHROPIC_BASE_URL",
  "ANTHROPIC_FOUNDRY_API_KEY",
  "CLAUDE_CODE_USE_BEDROCK",
  "CLAUDE_CODE_USE_VERTEX",
  "CLAUDE_CODE_USE_FOUNDRY",
]) {
  test(`rejects ${key} for model discovery and requests`, async () => {
    const env = { [key]: "1", ANTHROPIC_API_KEY: "pi-test-dummy" };
    const error = new RegExp(`refuses conflicting auth/backend overrides:.*${key}`);
    await assert.rejects(discoverClaudeModels(env), error);
    await assert.rejects(
      runClaudeRequest({
        model: "sonnet",
        frames: [],
        systemPrompt: "",
        manifest: [],
        extraBody: {},
        env,
      }),
      error,
    );
  });
}

test("runs a request through a stream-json Claude executable with an inherited API key", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-claude-code-test-"));
  const workingRoot = await realpath(root);
  const script = join(root, "fake-claude.mjs");
  await writeFile(
    script,
    `#!/usr/bin/env node
import readline from "node:readline";
import {appendFileSync, readFileSync} from "node:fs";
if ("ANTHROPIC_API_KEY" in process.env) throw new Error("API key leaked to Claude child");
if (process.argv.includes("auth") && process.argv.includes("status")) {
  if (process.env.AUTH_LOG) appendFileSync(process.env.AUTH_LOG, "status\\n");
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "test"}));
  process.exit(0);
}
if (process.argv.includes("--system-prompt-file")) {
  for (const name of ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING"]) {
    if (process.env[name] !== "1") throw new Error(\`worker privacy flag missing: \${name}\`);
  }
}
if (process.cwd() !== process.env.EXPECTED_CWD) throw new Error(\`wrong cwd: \${process.cwd()}\`);
if (process.env.CLAUDE_CODE_ENTRYPOINT !== "pi-agent") throw new Error(\`wrong entrypoint: \${process.env.CLAUDE_CODE_ENTRYPOINT}\`);
if (process.env.ENABLE_CLAUDEAI_MCP_SERVERS !== "0") throw new Error("claude.ai MCP servers enabled");
if (process.env.CLAUDE_CODE_ELEGANT_MEADOW !== "0") throw new Error("Claude Code request logging enabled");
if (process.env.CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH !== "16384") throw new Error("MCP description limit not raised");
if (process.env.EXPECT_PARENT_MARKERS_CLEAN === "1") {
  for (const name of ["CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_ENV_FILE", "CLAUDE_CODE_SSE_PORT", "CLAUDE_CODE_MESSAGING_TOKEN"]) {
    if (name in process.env) throw new Error(\`parent Claude Code marker leaked: \${name}\`);
  }
}
if (process.env.CLAUDE_CODE_DISABLE_FILE_MENTIONS !== "1") throw new Error("file mentions enabled");
if (process.env.CLAUDE_CODE_DISABLE_ATTACHMENTS !== "1") throw new Error("attachments enabled");
if (process.env.CLAUDE_CODE_SILENT_TURN_REMINDER !== "off") throw new Error("silent turn reminder enabled");
if (process.env.PROCESS_LOG) appendFileSync(process.env.PROCESS_LOG, \`\${process.pid}\\n\`);
const systemIndex = process.argv.indexOf("--system-prompt-file");
if (systemIndex >= 0 && readFileSync(process.argv[systemIndex + 1], "utf8") !== process.env.EXPECTED_SYSTEM_PROMPT) {
  throw new Error("wrong system prompt");
}
if (process.env.BLOCKED_INPUT_READY) {
  appendFileSync(process.env.BLOCKED_INPUT_READY, "ready");
  await new Promise(() => setInterval(() => {}, 1000));
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
let queryCount = 0;
// Real Claude Code echoes a frame's uuid on that frame's result.
const echoUuid = frame => frame.uuid ? {user_message_uuids: [frame.uuid]} : {};
const strayResult = {type: "result", subtype: "error_during_execution", is_error: true, num_turns: 0};
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type === "control_request" && frame.request?.subtype === "initialize") {
    console.log(JSON.stringify({
      type: "control_response",
      response: {
        subtype: "success",
        request_id: frame.request_id,
        response: {
          models: [
            {value: "default", resolvedModel: "claude-opus-5-5[1m]", displayName: "Default", description: "Opus with 1M context"},
            {value: "sonnet", resolvedModel: "claude-sonnet-5", displayName: "Sonnet", description: "Efficient", supportsAdaptiveThinking: true}
          ]
        }
      }
    }));
    continue;
  }
  if (frame.shouldQuery === false) {
    console.log(JSON.stringify({type: "result", num_turns: 0, ...echoUuid(frame)}));
    continue;
  }
  if (frame.type !== "user") continue;
  queryCount += 1;
  if (frame.message?.content?.some?.(block => block.type === "text" && block.text === "oversized-stdout")) {
    console.log(JSON.stringify({type: "system", detail: "x".repeat(32 * 1024 * 1024)}));
  }
  const requestedTool = frame.message?.content?.some?.(block => block.type === "text" && block.text === "call-tool");
  const text = queryCount === 1 ? "ok" : \`ok\${queryCount}\`;
  const id = queryCount === 1 ? "m_fake" : \`m_fake_\${queryCount}\`;
  const usage = {input_tokens: 3, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  if (requestedTool) {
    const content = [{type: "tool_use", id: "tool_fake", name: "mcp__pi__echo", input: {value: "test"}}];
    console.log(JSON.stringify({type: "stream_event", event: {type: "message_stop"}}));
    console.log(JSON.stringify({type: "assistant", message: {id, role: "assistant", content, stop_reason: "tool_use", usage}}));
    console.log(JSON.stringify({type: "result", subtype: "error_max_turns", is_error: true, usage, ...echoUuid(frame)}));
    continue;
  }
  if (process.env.NATIVE_ERROR) {
    const content = [{type: "text", text: "Usage limit"}];
    console.log(JSON.stringify({type: "assistant", error: "rate_limit", message: {id, role: "assistant", content, usage}}));
    console.log(JSON.stringify({type: "result", subtype: "success", is_error: true, usage, ...echoUuid(frame)}));
    continue;
  }
  const events = [
    {type: "message_start", message: {id, role: "assistant", content: [], usage}},
    {type: "content_block_start", index: 0, content_block: {type: "text", text: ""}},
    {type: "content_block_delta", index: 0, delta: {type: "text_delta", text}},
    {type: "content_block_stop", index: 0},
    {type: "message_delta", delta: {stop_reason: "end_turn"}, usage},
    {type: "message_stop"}
  ];
  for (const event of events) console.log(JSON.stringify({type: "stream_event", event}));
  console.log(JSON.stringify({type: "assistant", message: {id, role: "assistant", content: [{type: "text", text}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage, ...echoUuid(frame)}));
  // A result no turn waits for stays buffered until the next turn reads it.
  if (process.env.STALE_RESULT === "foreign") console.log(JSON.stringify({...strayResult, user_message_uuids: ["other"]}));
  if (process.env.STALE_RESULT === "bare") console.log(JSON.stringify(strayResult));
}
if (process.env.EXIT_LOG) appendFileSync(process.env.EXIT_LOG, "eof");
`,
    "utf8",
  );
  // Windows cannot execute a shebang script directly; go through a .cmd shim,
  // which also exercises the extension's cmd.exe launch path.
  const executable = process.platform === "win32" ? join(root, "fake-claude.cmd") : script;
  if (executable !== script) {
    await writeFile(executable, `@ECHO off\r\n"${process.execPath}" "${script}" %*\r\n`, "utf8");
  }
  await chmod(executable, 0o755);

  const events: string[] = [];
  const originalApiKey = process.env.ANTHROPIC_API_KEY;
  const originalAuthLog = process.env.AUTH_LOG;
  const originalAgentDir = process.env.PI_CODING_AGENT_DIR;
  const parentMarkers = {
    CLAUDECODE: "1",
    CLAUDE_CODE_SESSION_ID: "outer-session",
    CLAUDE_ENV_FILE: join(root, "outer-env.sh"),
    CLAUDE_CODE_SSE_PORT: "12345",
    CLAUDE_CODE_MESSAGING_TOKEN: "outer-token",
  } as const;
  const originalParentMarkers: Record<string, string | undefined> = {};
  for (const name of Object.keys(parentMarkers)) originalParentMarkers[name] = process.env[name];
  const authLog = join(root, "auth.log");
  const exitLog = join(root, "exit.log");
  try {
    process.env.ANTHROPIC_API_KEY = "pi-test-dummy";
    for (const [name, value] of Object.entries(parentMarkers)) process.env[name] = value;
    // Keep the saved login status out of the real agent directory.
    process.env.PI_CODING_AGENT_DIR = join(root, "agent");
    const provider = createClaudeCodeProvider();
    process.env.AUTH_LOG = authLog;
    const check = () => provider.auth.apiKey?.check?.({
      ctx: {
        env: async (name) => (name === "PI_CLAUDE_CODE_COMMAND" ? executable : undefined),
        fileExists: async () => false,
      },
      signal: new AbortController().signal,
    });
    const authChecks = await Promise.all(Array.from({ length: 12 }, check));
    assert.deepEqual(authChecks.map((auth) => auth?.type), Array(12).fill("oauth"));
    assert.equal((await check())?.type, "oauth");
    assert.equal(await readFile(authLog, "utf8"), "status\n");
    assert.equal(provider.auth.oauth?.isSubscription, true);
    await assert.rejects(
      provider.auth.oauth!.login({
        signal: new AbortController().signal,
        prompt: async () => "",
        notify: () => {},
      }),
      /claude auth login/,
    );

    const explicitEnv = Object.freeze({
      PATH: process.env.PATH,
      PI_CLAUDE_CODE_COMMAND: executable,
      EXPECTED_CWD: process.cwd(),
      ANTHROPIC_API_KEY: "pi-test-explicit-dummy",
    });
    assert.equal((await getClaudeStatus(explicitEnv)).subscription, true);
    for (const env of [
      { PI_CLAUDE_CODE_COMMAND: executable, EXPECTED_CWD: process.cwd() },
      explicitEnv,
    ]) {
      const discovered = await discoverClaudeModels(env, undefined, 5_000);
      assert.deepEqual(discovered.map((model) => model.value), ["default", "sonnet"]);
    }

    const result = await runClaudeRequest({
      model: "sonnet",
      cwd: workingRoot,
      frames: [
        { type: "user", message: { role: "user", content: [{ type: "text", text: "old" }] }, shouldQuery: false },
        { type: "assistant", message: { role: "assistant", content: [{ type: "text", text: "old reply" }] } },
        { type: "user", message: { role: "user", content: [{ type: "text", text: "new" }] } },
      ],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: {
        PI_CLAUDE_CODE_COMMAND: executable,
        EXPECTED_CWD: workingRoot,
        EXIT_LOG: exitLog,
        EXPECTED_SYSTEM_PROMPT: "system",
        EXPECT_PARENT_MARKERS_CLEAN: "1",
      },
      timeoutMs: 5_000,
      onEvent: (event) => events.push(event.type),
    });
    assert.equal(result.message.id, "m_fake");
    assert.equal(result.message.stop_reason, "end_turn");
    assert.equal(result.usage.input_tokens, 3);
    assert.equal(result.relay.upstreamRequests, 0);
    assert.equal(events.at(-1), "message_stop");
    // The worker is discarded in the background so the reply isn't held while
    // Claude Code flushes telemetry and exits.
    let exitText = "";
    for (let attempt = 0; attempt < 100; attempt++) {
      exitText = await readFile(exitLog, "utf8").catch(() => "");
      if (exitText === "eof") break;
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.equal(exitText, "eof");

    const processLog = join(root, "processes.log");
    const spawnCount = async () =>
      (await readFile(processLog, "utf8")).trim().split("\n").filter(Boolean).length;
    const common = {
      model: "sonnet",
      cwd: workingRoot,
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: {
        PI_CLAUDE_CODE_COMMAND: executable,
        EXPECTED_CWD: workingRoot,
        EXPECTED_SYSTEM_PROMPT: "system",
        PROCESS_LOG: processLog,
        ANTHROPIC_API_KEY: explicitEnv.ANTHROPIC_API_KEY,
      },
      timeoutMs: 5_000,
    };
    const first = await runClaudeRequest({
      ...common,
      sessionId: "stable-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "one" }] } }],
    });
    const second = await runClaudeRequest({
      ...common,
      sessionId: "stable-session",
      frames: [
        {
          type: "user",
          message: { role: "user", content: [{ type: "text", text: "one" }] },
          shouldQuery: false,
        },
        // prepareFrames tags replayed turns with their model; that must not break continuation.
        { type: "assistant", message: { role: "assistant", content: first.message.content, model: "opus" } },
        { type: "user", message: { role: "user", content: [{ type: "text", text: "two" }] } },
      ],
    });
    assert.equal(second.message.id, "m_fake_2");
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, 1);
    assert.equal(cachedClaudeProcessCount(), 1);

    // A branch mismatch replaces the warm process instead of risking stale
    // hidden Claude state.
    const branched = await runClaudeRequest({
      ...common,
      sessionId: "stable-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "branch" }] } }],
    });
    assert.equal(branched.message.id, "m_fake");
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, 2);

    // Retained workers are deliberately bounded. Creating two more sessions
    // evicts the least-recently-used idle worker and leaves only two alive.
    for (const sessionId of ["second-session", "third-session"]) {
      await runClaudeRequest({
        ...common,
        sessionId,
        frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: sessionId }] } }],
      });
    }
    assert.equal(cachedClaudeProcessCount(), 2);
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, 4);

    // A tool call makes Claude's hidden history diverge because its inert MCP
    // server has already returned a denial. The tainted worker is discarded and
    // a clean replacement is pre-warmed in the background while Pi runs the tool,
    // so the follow-up tool_result turn reuses that fresh pre-replayed process.
    const toolCommon = {
      ...common,
      manifest: [
        {
          name: "echo",
          description: "Echo a value",
          inputSchema: { type: "object", properties: { value: { type: "string" } } },
        },
      ],
      extraBody: {
        tools: [
          {
            name: "mcp__pi__echo",
            description: "Echo a value",
            input_schema: { type: "object", properties: { value: { type: "string" } } },
          },
        ],
      },
    };
    const toolCall = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "call-tool" }] } }],
    });
    assert.equal(toolCall.message.stop_reason, "tool_use");
    // Tainted worker discarded; replacement pre-warmed within the two-worker cap.
    assert.equal(cachedClaudeProcessCount(), 2);
    const afterTool = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-session",
      frames: [
        {
          type: "user",
          message: { role: "user", content: [{ type: "text", text: "call-tool" }] },
          shouldQuery: false,
        },
        { type: "assistant", message: { role: "assistant", content: toolCall.message.content } },
        {
          type: "user",
          message: {
            role: "user",
            content: [{ type: "tool_result", tool_use_id: "tool_fake", content: "echoed" }],
          },
        },
      ],
    });
    assert.equal(afterTool.message.id, "m_fake");
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, 6);

    // Also cover the case where pre-warming finishes before the tool returns.
    const settledToolCall = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-settled-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "call-tool" }] } }],
    });
    assert.equal(settledToolCall.message.stop_reason, "tool_use");
    // Wait for the pre-warm worker's spawn to show up before taking the baseline.
    let countBeforeSettledFollowup = await spawnCount();
    for (let attempt = 0; attempt < 80 && countBeforeSettledFollowup < 8; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 25));
      countBeforeSettledFollowup = await spawnCount();
    }
    assert.ok(countBeforeSettledFollowup >= 8, `expected pre-warmed spawn, got ${countBeforeSettledFollowup}`);
    const afterSettledTool = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-settled-session",
      frames: [
        {
          type: "user",
          message: { role: "user", content: [{ type: "text", text: "call-tool" }] },
          shouldQuery: false,
        },
        { type: "assistant", message: { role: "assistant", content: settledToolCall.message.content } },
        {
          type: "user",
          message: {
            role: "user",
            content: [{ type: "tool_result", tool_use_id: "tool_fake", content: "echoed" }],
          },
        },
      ],
    });
    assert.equal(afterSettledTool.message.id, "m_fake");
    // No extra spawn: the pre-warmed worker already moved into processCache and was reused.
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, countBeforeSettledFollowup);

    // If the session branches instead of sending the expected tool result, the
    // pre-warmed worker is discarded cleanly and replaced by a fresh process.
    const secondToolCall = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-branch-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "call-tool" }] } }],
    });
    assert.equal(secondToolCall.message.stop_reason, "tool_use");
    assert.equal(cachedClaudeProcessCount(), 2);
    const branchedAfterTool = await runClaudeRequest({
      ...toolCommon,
      sessionId: "tool-branch-session",
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "different-branch" }] } }],
    });
    assert.equal(branchedAfterTool.message.id, "m_fake");
    // An aborted pre-warm worker may still be finishing its spawn/close in the
    // background; wait for the spawn log to settle before taking the baseline.
    let countAfterToolBranch = await spawnCount();
    for (let attempt = 0; attempt < 40; attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 25));
      const next = await spawnCount();
      if (next === countAfterToolBranch) break;
      countAfterToolBranch = next;
    }
    assert.ok(countAfterToolBranch >= countBeforeSettledFollowup + 2);
    assert.equal(explicitEnv.ANTHROPIC_API_KEY === "pi-test-explicit-dummy", true);
    assert.equal(common.env.ANTHROPIC_API_KEY === "pi-test-explicit-dummy", true);
    assert.equal(process.env.ANTHROPIC_API_KEY === "pi-test-dummy", true);

    // A late result for another user message must not end the next warm turn.
    const warmTurns = async (sessionId: string, extra: Record<string, string>) => {
      const warm = { ...common, env: { ...common.env, ...extra }, sessionId };
      const one = await runClaudeRequest({ ...warm, frames: [userFrame("one")] });
      return runClaudeRequest({
        ...warm,
        frames: [
          { ...userFrame("one"), shouldQuery: false },
          { type: "assistant", message: { role: "assistant", content: one.message.content } },
          userFrame("two"),
        ],
      });
    };
    const foreign = await warmTurns("foreign-session", { STALE_RESULT: "foreign" });
    assert.equal(foreign.message.id, "m_fake_2");
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, countAfterToolBranch + 1);

    // A stray result without a uuid fails the warm turn before any output, so
    // it is replayed once on a fresh process.
    const bare = await warmTurns("bare-session", { STALE_RESULT: "bare" });
    assert.equal(bare.message.id, "m_fake");
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, countAfterToolBranch + 3);

    // A replay frame larger than the pipe buffer can block before the worker
    // reads stdin. Cancellation must release the writer and allow a fresh turn.
    const ready = join(root, "blocked-input-ready");
    const controller = new AbortController();
    const reason = new Error("cancel during blocked replay write");
    const pending = runClaudeRequest({
      ...common,
      env: { ...common.env, BLOCKED_INPUT_READY: ready },
      signal: controller.signal,
      sessionId: "blocked-session",
      frames: [userFrame("x".repeat(2 * 1024 * 1024))],
    });
    const rejected = assert.rejects(pending, (error) => error === reason);
    // Attach before awaiting the worker's readiness marker; an unexpected early
    // rejection must not become an unhandled rejection while polling.
    void rejected.catch(() => {});
    try {
      const deadline = performance.now() + 3000;
      while (!(await readFile(ready, "utf8").catch(() => undefined))) {
        assert.ok(performance.now() < deadline, "worker never reached the blocked stdin fixture");
        await new Promise((resolve) => setTimeout(resolve, 10));
      }
    } finally {
      controller.abort(reason);
      await rejected;
    }
    const restarted = await runClaudeRequest({ ...common, sessionId: "blocked-session", frames: [userFrame("next")] });
    assert.equal(restarted.message.id, "m_fake");

    // Pi's uncached summary has no session ID. It must not enter the warm
    // transcript or displace its worker while the session is idle.
    const summary = await runClaudeRequest({ ...common, frames: [userFrame("isolated summary")] });
    assert.equal(summary.message.id, "m_fake");
    const resumed = await runClaudeRequest({
      ...common,
      sessionId: "blocked-session",
      frames: [
        { ...userFrame("next"), shouldQuery: false },
        { type: "assistant", message: { role: "assistant", content: restarted.message.content } },
        userFrame("resume"),
      ],
    });
    assert.equal(resumed.message.id, "m_fake_2");

    // A framing failure is not stale history: do not replay it on a second
    // worker. The next request in the same session must still be usable.
    await closeClaudeProcesses();
    const overflow = { ...common, sessionId: "overflow-session" };
    const prime = await runClaudeRequest({ ...overflow, frames: [userFrame("prime")] });
    const beforeOverflow = await readFile(processLog, "utf8");
    const overflowPid = Number(beforeOverflow.trim().split("\n").at(-1));
    await assert.rejects(runClaudeRequest({
      ...overflow,
      frames: [
        { ...userFrame("prime"), shouldQuery: false },
        { type: "assistant", message: { role: "assistant", content: prime.message.content } },
        userFrame("oversized-stdout"),
      ],
    }), /Agent frame exceeds 33554432 bytes/);
    assert.equal(await readFile(processLog, "utf8"), beforeOverflow, "overflow must not trigger a replay");
    assert.equal(cachedClaudeProcessCount(), 0);
    assert.throws(() => process.kill(overflowPid, 0), { code: "ESRCH" });
    const recovered = await runClaudeRequest({ ...overflow, frames: [userFrame("after overflow")] });
    assert.equal(recovered.message.id, "m_fake");

    // A native error assistant reports its text, not an incomplete response.
    await assert.rejects(
      runClaudeRequest({ ...common, env: { ...common.env, NATIVE_ERROR: "1" }, frames: [userFrame("one")] }),
      /Claude Code API error: Usage limit/,
    );
  } finally {
    if (originalApiKey === undefined) delete process.env.ANTHROPIC_API_KEY;
    else process.env.ANTHROPIC_API_KEY = originalApiKey;
    if (originalAuthLog === undefined) delete process.env.AUTH_LOG;
    else process.env.AUTH_LOG = originalAuthLog;
    if (originalAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = originalAgentDir;
    for (const name of Object.keys(parentMarkers)) {
      const value = originalParentMarkers[name];
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

/**
 * Run one turn through a fake Claude Code that, like the real one, reads the
 * relayed response and retries once natively. `upstream` answers the relayed
 * request; without it the relay points at a closed port.
 */
async function failingUpstreamTurn(
  upstream?: (request: http.IncomingMessage, response: http.ServerResponse) => void,
): Promise<{ message: string; retryable: boolean }> {
  let server: http.Server | undefined;
  let port: number;
  if (upstream) {
    server = http.createServer(upstream);
    await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", resolve));
    const address = server.address();
    if (!address || typeof address === "string") throw new Error("missing address");
    port = address.port;
  } else {
    // Reserve a port, then close it so connecting is refused.
    const probe = http.createServer();
    await new Promise<void>((resolve) => probe.listen(0, "127.0.0.1", resolve));
    port = (probe.address() as { port: number }).port;
    await new Promise<void>((resolve) => probe.close(() => resolve()));
  }

  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-upstream-")));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type !== "user") continue;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await fetch(\`\${process.env.ANTHROPIC_BASE_URL}/v1/messages\`, {
        method: "POST",
        body: JSON.stringify({messages: [frame.message]}),
      });
      await response.text();
      const status = response.headers.get("anthropic-ratelimit-unified-status");
      const resetsAt = Number(response.headers.get("anthropic-ratelimit-unified-reset"));
      if (status && !response.headers.get("x-test-no-native-limit-event")) {
        console.log(JSON.stringify({type: "rate_limit_event", rate_limit_info: {status, resetsAt}}));
      }
    } catch {}
  }
  console.log(JSON.stringify({type: "result", subtype: "error_during_execution", is_error: true}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);

  try {
    const error = await runClaudeRequest({
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "hi" }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: executable },
      upstreamUrl: `http://127.0.0.1:${port}`,
      timeoutMs: 5_000,
    }).then(
      () => assert.fail("expected the upstream failure to fail the turn"),
      (error: Error) => error,
    );
    const failed = { role: "assistant", stopReason: "error", errorMessage: error.message } as AssistantMessage;
    return { message: error.message, retryable: isRetryableAssistantError(failed) };
  } finally {
    closeClaudeProcesses();
    if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
}

test("reports a dropped upstream stream as a retryable error", async () => {
  // Anthropic answers 200, starts streaming, then the connection drops.
  const { message, retryable } = await failingUpstreamTurn(async (request, response) => {
    for await (const _chunk of request);
    response.writeHead(200, { "content-type": "text/event-stream" });
    const usage = { input_tokens: 2, output_tokens: 0 };
    response.write(
      `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "m1", role: "assistant", content: [], usage } })}\n\n`,
    );
    setTimeout(() => response.socket?.destroy(), 20);
  });
  assert.match(message, /status 200, capture incomplete/);
  assert.match(message, /native retries denied 1/);
  assert.equal(retryable, true);
});

test("reports an upstream connection lost before a response as a retryable error", async () => {
  // The connection drops before Anthropic sends a status.
  const hangUp = await failingUpstreamTurn(async (request) => {
    for await (const _chunk of request);
    request.socket.destroy();
  });
  assert.match(hangUp.message, /connection lost before a response \(status unknown/);
  assert.match(hangUp.message, /relay failure Error: socket hang up/);
  assert.equal(hangUp.retryable, true);

  // The connection is refused outright; the reason lives in the error code.
  const refused = await failingUpstreamTurn();
  assert.match(refused.message, /connection lost before a response \(status unknown/);
  assert.match(refused.message, /ECONNREFUSED/);
  assert.equal(refused.retryable, true);
});

test("reports upstream 5xx as retryable and keeps 4xx non-retryable", async () => {
  // 529 (overloaded) is not in Pi's status list and may come without a body.
  const overloaded = await failingUpstreamTurn(async (request, response) => {
    for await (const _chunk of request);
    response.writeHead(529).end();
  });
  assert.match(overloaded.message, /upstream server error \(status 529/);
  assert.equal(overloaded.retryable, true);

  const invalid = await failingUpstreamTurn(async (request, response) => {
    for await (const _chunk of request);
    response
      .writeHead(400, { "content-type": "application/json" })
      .end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "bad request" } }));
  });
  assert.match(invalid.message, /Incomplete Claude Code upstream response \(status 400.*upstream said: bad request/);
  assert.equal(invalid.retryable, false);
});

test("accepts a string first prompt and keeps the original image note in a tool result", () => {
  const user = { role: "user", content: [text("/path/to/image.png")] };
  const image = { type: "image", source: { type: "base64", media_type: "image/png", data: "AAAA" } };
  const scaled = { ...image, source: { ...image.source, data: "BBBB" } };
  const note = text("[Image: original 728x2490, displayed at 585x2000. Multiply coordinates by 1.24 to map to original image.]");
  const call = { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] };
  const result = (blocks: unknown[]) => ({ role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: blocks }] });
  assert.deepEqual(
    rewrite([{ ...user, content: "/path/to/image.png" }, call, result([scaled, note, text(memory)])],
      framesFor([user, call, result([image, note])])),
    [user, call, result([scaled, note])],
  );
});

test("normalizes moving native dates without losing a date change or a Pi system update", () => {
  const initialDate = "Today's date is 2026-12-07.";
  const currentDate = "Today's date is 2026-12-08.";
  const nativeDate = (content: string) => ({ role: "system", content });
  const user = { role: "user", content: [text("go")] };
  const next = { role: "user", content: [text("next")] };
  const assistant = { role: "assistant", content: [text("done")] };
  const snapshot = [{ ...nativeDate(`environment\n${initialDate}`), output_config: { effort: "low" } }];
  const frames = framesFor([user, assistant, next]);
  const cold = rewrite([user, nativeDate(initialDate), assistant, next, nativeDate(currentDate)], frames, snapshot);
  const warm = rewrite([user, nativeDate(initialDate), assistant, nativeDate(currentDate), next], frames, snapshot);
  assert.deepEqual(cold, warm);
  assert.equal(cold[1]!.content, `environment\n${initialDate}`);
  assert.ok(!("output_config" in cold[1]!));
  assert.deepEqual(cold.at(-1), nativeDate(currentDate));
  const injected = rewrite([user, nativeDate(initialDate), assistant, nativeDate(initialDate), next], frames, snapshot,
    [{ beforeAssistant: null, content: [text(currentDate)] }]);
  assert.deepEqual(withoutMarkers(injected.at(-1)), { role: "system", content: [text(currentDate)] });
});

test("keeps at most four breakpoints in prompt order without altering tool arguments", () => {
  const marker = { type: "ephemeral" };
  const marked = (label: string) => ({ ...text(label), cache_control: marker });
  const messages = [
    { role: "user", content: [marked("first")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: { cache_control: 42 } }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "ok", cache_control: marker }] },
    { role: "system", content: [marked("final")] },
  ];
  const tools = [{ name: "read", cache_control: marker }];
  const system = [marked("identity"), marked("prompt")];
  const result = JSON.parse(rewriteInitialRequest(Buffer.from(JSON.stringify({ messages, tools, system })), framesFor(messages), undefined).toString());
  // Six markers arrive; the two dropped are the oldest message boundary and
  // Claude Code's older system block. The tool schemas and the newest system
  // block stay, as does the last turn.
  assert.deepEqual(result.tools[0].cache_control, marker);
  assert.equal(result.system[0].cache_control, undefined);
  assert.deepEqual(result.system[1].cache_control, marker);
  assert.equal(result.messages[0].content[0].cache_control, undefined);
  assert.equal(result.messages[1].content[0].input.cache_control, 42);
  assert.deepEqual(result.messages[2].content[0].cache_control, marker);
  assert.deepEqual(result.messages[3].content[0].cache_control, marker);
});

test("classifies transient SSE errors even with HTTP 200", async () => {
  for (const [type, retryable] of [["api_error", true], ["overloaded_error", true], ["invalid_request_error", false]] as const) {
    const result = await failingUpstreamTurn(async (request, response) => {
      for await (const _chunk of request);
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.end(`event: error\ndata: ${JSON.stringify({ type: "error", error: { type, message: "error detail" } })}\n\n`);
    });
    assert.match(result.message, new RegExp(retryable ? "upstream server error" : "Incomplete Claude Code upstream response"));
    assert.equal(result.retryable, retryable);
  }
});

test("keeps image-only replay boundaries and does not steal media notes across text", () => {
  const image = (data: string): Block => ({ type: "image", source: { type: "base64", media_type: "image/png", data } });
  const removed = text("[media removed: request limit.]");
  const first = { role: "user", content: [image("old")] };
  const call = { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] };
  const result = (content: Block[]) => ({ role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content }] });
  const canonical = [first, call, result([image("old1"), text("between"), image("old2"), image("new")])];
  const wire = [{ ...first, content: [text(memory)] }, call, result([text("between"), removed, image("scaled")])];
  const rewritten = rewrite(wire, framesFor(canonical));
  assert.deepEqual(rewritten[0]?.content, [text("[Image removed to fit the request's media limit.]")]);
  assert.deepEqual(rewritten[2], result([text("between"), removed, image("scaled")]));
  assert.throws(
    () => rewrite([wire[0]!, call, result([image("old1"), text("between"), removed])], framesFor(canonical)),
    /lost images outside the oldest-first order/,
  );
});

test("reports a future plan-limit reset only on HTTP 429", async () => {
  const now = Math.floor(Date.now() / 1000);
  for (const [status, limit, reset, expectsWait] of [
    [429, "rejected", now + 7200, true],
    [429, "rejected", (now + 7200) * 1000, false],
    [429, "rejected", now - 60, false],
    [429, "allowed_warning", now + 7200, false],
    [400, "rejected", now + 7200, false],
  ] as const) {
    const result = await failingUpstreamTurn(async (request, response) => {
      for await (const _chunk of request);
      response.writeHead(status, {
        "content-type": "application/json",
        "anthropic-ratelimit-unified-status": limit,
        "anthropic-ratelimit-unified-reset": String(reset),
        "x-test-no-native-limit-event": "1",
      }).end(JSON.stringify({ type: "error", error: { type: "rate_limit_error", message: "limit detail" } }));
    });
    assert.match(result.message, new RegExp(`status ${status}.*limit detail`));
    const wait = result.message.match(/, retry after (\d+)s\)$/);
    if (expectsWait) assert.ok(Number(wait?.[1]) > 7100 && Number(wait?.[1]) <= 7200, result.message);
    else assert.equal(wait, null, result.message);
  }
});

test("routes the relay to PI_CLAUDE_CODE_UPSTREAM_URL and forwards Pi metadata headers", async () => {
  const seen: Array<{ url: string; headers: http.IncomingHttpHeaders }> = [];
  const server = http.createServer(async (request, response) => {
    for await (const _chunk of request);
    seen.push({ url: request.url ?? "", headers: request.headers });
    response.writeHead(400, { "content-type": "application/json" });
    response.end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "stop here" } }));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;

  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-upstream-env-")));
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type !== "user") continue;
  try {
    const response = await fetch(\`\${process.env.ANTHROPIC_BASE_URL}/v1/messages\`, {
      method: "POST",
      headers: {authorization: "Bearer claude-code-oauth"},
      body: JSON.stringify({messages: [frame.message]}),
    });
    await response.text();
  } catch {}
  console.log(JSON.stringify({type: "result", subtype: "error_during_execution", is_error: true}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);
  // Windows cannot spawn a .mjs file directly; run it through a .cmd shim there.
  const command =
    process.platform === "win32"
      ? await writeFile(join(root, "fake-claude.cmd"), `@"${process.execPath}" "${executable}" %*\r\n`, "utf8").then(() =>
          join(root, "fake-claude.cmd"),
        )
      : executable;

  try {
    await runClaudeRequest({
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "hi" }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: {
        PI_CLAUDE_CODE_COMMAND: command,
        PI_CLAUDE_CODE_UPSTREAM_URL: `http://127.0.0.1:${port}/bili/https://api.anthropic.com`,
      },
      headers: { "x-bili-plugin-conversation": "pi-session-1", authorization: "Bearer pi-must-not-win" },
      timeoutMs: 5_000,
    }).catch(() => undefined);

    assert.equal(seen.length, 1);
    assert.equal(seen[0]!.url, "/bili/https://api.anthropic.com/v1/messages");
    assert.equal(seen[0]!.headers["x-bili-plugin-conversation"], "pi-session-1");
    assert.equal(seen[0]!.headers.authorization, "Bearer claude-code-oauth");
  } finally {
    closeClaudeProcesses();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});

test("records one trace line per turn with the request shape and usage", async () => {
  const upstreamBodies: string[] = [];
  const upstream = http.createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    upstreamBodies.push(body);
    response.writeHead(200, { "content-type": "text/event-stream", "request-id": "req_trace" });
    const usage = { input_tokens: 9, output_tokens: 4, cache_read_input_tokens: 1200, cache_creation_input_tokens: 300 };
    const events = [
      { type: "message_start", message: { id: "m_trace", role: "assistant", content: [], usage } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "traced" } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn" }, usage },
      { type: "message_stop" },
    ];
    response.end(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""));
  });
  await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
  const port = (upstream.address() as { port: number }).port;

  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-trace-turn-")));
  const traceDirectory = join(root, "trace");
  const executable = join(root, "fake-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.type !== "user") continue;
  await fetch(process.env.ANTHROPIC_BASE_URL + "/v1/messages", {
    method: "POST",
    headers: {"content-type": "application/json"},
    body: JSON.stringify({
      model: "claude-sonnet-4-5-20250929",
      max_tokens: 1024,
      system: [{type: "text", text: "secret system prompt", cache_control: {type: "ephemeral"}}],
      tools: [{name: "bash", description: "run", input_schema: {type: "object"}, cache_control: {type: "ephemeral"}}],
      messages: [frame.message],
    }),
  }).then((response) => response.text());
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage: {input_tokens: 9, output_tokens: 4}}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);

  try {
    await runClaudeRequest({
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "hi" }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: executable, PI_CLAUDE_CODE_TRACE_DIR: traceDirectory },
      upstreamUrl: `http://127.0.0.1:${port}`,
      timeoutMs: 5_000,
    });

    assert.equal(upstreamBodies.length, 1);
    const trace = await requestTrace({ PI_CLAUDE_CODE_TRACE_DIR: traceDirectory });
    assert.ok(trace);
    await trace.flush();

    // The directory also holds the digest key, so count the trace files only.
    const files = (await readdir(traceDirectory)).filter((name) => name.endsWith(".jsonl"));
    assert.equal(files.length, 1);
    const text = await readFile(join(traceDirectory, files[0]!), "utf8");
    const lines = text.trimEnd().split("\n");
    assert.equal(lines.length, 1);

    const entry = JSON.parse(lines[0]!);
    assert.equal(entry.outcome, "ok");
    assert.equal(entry.continuation, false);
    assert.equal(entry.request.model, "claude-sonnet-4-5-20250929");
    assert.ok(entry.request.cacheBreakpoints.includes("system[0]:ephemeral"));
    assert.ok(entry.request.cacheBreakpoints.includes("tools[0]:bash:ephemeral"));
    assert.equal(entry.forwarded.messages.length, 1);
    assert.equal(entry.response.status, 200);
    assert.equal(entry.response.requestId, "req_trace");
    assert.equal(entry.response.complete, true);
    assert.equal(entry.response.usage.input, 9);
    assert.equal(entry.response.usage.cacheRead, 1200);
    assert.equal(entry.response.usage.cacheWrite, 300);
    assert.ok(!text.includes("secret system prompt"));
  } finally {
    closeClaudeProcesses();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});

/** A worker that answers one turn and lingers after stdin EOF for three seconds. */
async function writeLingeringWorker(root: string): Promise<{ script: string; processLog: string }> {
  const script = join(root, "slow-exit.mjs");
  await writeFile(
    script,
    `#!/usr/bin/env node
import { appendFileSync } from "node:fs";
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
// Logged only for a worker, so an auth-status child is not counted as a spawn.
if (process.env.PROCESS_LOG) appendFileSync(process.env.PROCESS_LOG, process.pid + "\\n");
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.shouldQuery === false) {
    console.log(JSON.stringify({type: "result", num_turns: 0}));
    continue;
  }
  if (frame.type !== "user") continue;
  const usage = {input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  console.log(JSON.stringify({type: "stream_event", event: {type: "message_stop"}}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_slow", role: "assistant", content: [{type: "text", text: "ok"}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
// Stay alive after stdin EOF, so a close that waits for this process is visible.
await new Promise((resolve) => setTimeout(resolve, 1500));
`,
    "utf8",
  );
  await chmod(script, 0o755);
  return { script, processLog: join(root, "processes.log") };
}

test("a turn does not wait for an evicted worker to shut down", async () => {
  // Eviction used to close the victim while holding the manager lock that a
  // spawn also needs, so one session's reply waited on another session's
  // shutdown (stdin EOF, then a SIGTERM grace period).
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-evict-")));
  const { script, processLog } = await writeLingeringWorker(root);

  const turn = (sessionId: string) =>
    runClaudeRequest({
      sessionId,
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: sessionId }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: script, PROCESS_LOG: processLog },
      timeoutMs: 5_000,
    });

  const alive = (pid: number) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };
  const spawned = async () =>
    (await readFile(processLog, "utf8").catch(() => "")).trim().split("\n").filter(Boolean).map(Number);

  try {
    await turn("first-session");
    await turn("second-session");
    assert.equal(cachedClaudeProcessCount(), 2);
    const before = await spawned();
    assert.equal(before.length, 2);

    // The cache is full, so this turn evicts the least-recently-used worker.
    const startedAt = Date.now();
    await turn("third-session");
    const elapsed = Date.now() - startedAt;
    assert.equal(cachedClaudeProcessCount(), 2);

    const [evicted] = before;
    assert.ok(alive(evicted!), `the turn returned after ${elapsed}ms, before the evicted worker exited`);

    // The close was started, not dropped: the worker leaves shortly after.
    let gone = false;
    for (let attempt = 0; attempt < 150 && !gone; attempt += 1) {
      gone = !alive(evicted!);
      if (!gone) await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.ok(gone, "the evicted worker still shuts down");
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("a dead cached worker is dropped instead of evicting a live one", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-dead-")));
  const { script, processLog } = await writeLingeringWorker(root);
  const turn = (sessionId: string) =>
    runClaudeRequest({
      sessionId,
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: sessionId }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: script, PROCESS_LOG: processLog },
      timeoutMs: 5_000,
    });
  const alive = (pid: number) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };

  const relays = () => process.getActiveResourcesInfo().filter((kind) => kind === "TCPServerWrap").length;
  const relaysBefore = relays();

  try {
    await turn("older-session");
    await turn("newer-session");
    assert.equal(cachedClaudeProcessCount(), 2);
    const [older, newer] = (await readFile(processLog, "utf8")).trim().split("\n").map(Number);

    // Claude Code can exit between turns. The newer entry is now a corpse whose
    // `lastUsed` is the most recent, which is exactly what lures an eviction.
    process.kill(newer!, "SIGKILL");
    for (let attempt = 0; attempt < 100 && alive(newer!); attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.equal(alive(newer!), false);

    await turn("third-session");
    assert.equal(cachedClaudeProcessCount(), 2);
    assert.ok(alive(older!), "the live worker of another session was not evicted for a corpse");

    // A worker whose child died still owns a listening relay. Leaving that
    // server open keeps Pi's process alive after the session ends.
    await closeClaudeProcesses();
    assert.equal(relays(), relaysBefore, "no relay server outlived its worker");
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("reports the worker's own exit instead of killing it to learn the exit", async () => {
  // Diagnostics used to call stop(), which ends stdin and then SIGTERMs. A worker
  // that closes stdout and exits a moment later was killed by the very code that
  // reported the failure, so the message named the signal and dropped both the
  // exit code and the stderr tail that held the reason.
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-exit-")));
  const script = join(root, "late-exit.mjs");
  await writeFile(
    script,
    `#!/usr/bin/env node
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
// A closing stdout is not an exit: this worker needs a moment to shut down, and
// ignores stdin EOF so its exit belongs to itself.
process.stdin.on("end", () => {});
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
input.once("line", () => {
  process.stderr.write("cleanup failed: session socket\\n");
  process.stdout.end();
  setTimeout(() => process.exit(3), 1200);
});
`,
    "utf8",
  );
  await chmod(script, 0o755);
  try {
    const error = await runClaudeRequest({
      sessionId: "exit-report",
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "go" }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: script },
      timeoutMs: 10_000,
    }).then(() => undefined, (cause: Error) => cause);
    assert.ok(error, "the turn fails when stdout ends without a response");
    assert.match(error.message, /Claude Code exited before completing its response/u);
    assert.match(error.message, /exit 3/u, "the message reports the worker's own exit code");
    assert.match(error.message, /cleanup failed: session socket/u, "and the stderr tail that explains it");
    assert.doesNotMatch(error.message, /SIGTERM|killed by/u, "the diagnostic must not kill the worker it is diagnosing");
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

/** A worker whose auth probe can be made slow per request, so a spawn is visibly long. */
async function writeSlowProbeWorker(root: string): Promise<{ script: string; probeLog: string }> {
  const script = join(root, "slow-probe.mjs");
  await writeFile(
    script,
    `#!/usr/bin/env node
import { appendFileSync } from "node:fs";
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  if (process.env.PROBE_LOG) appendFileSync(process.env.PROBE_LOG, "probe\\n");
  const delay = Number(process.env.AUTH_DELAY_MS || 0);
  if (delay > 0) await new Promise((resolve) => setTimeout(resolve, delay));
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
// Logged only for a worker, so an auth-status child is not counted as a spawn.
if (process.env.PROCESS_LOG) appendFileSync(process.env.PROCESS_LOG, process.pid + "\\n");
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.shouldQuery === false) {
    console.log(JSON.stringify({type: "result", num_turns: 0}));
    continue;
  }
  if (frame.type !== "user") continue;
  const usage = {input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  console.log(JSON.stringify({type: "stream_event", event: {type: "message_stop"}}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_probe", role: "assistant", content: [{type: "text", text: "ok"}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
`,
    "utf8",
  );
  await chmod(script, 0o755);
  return { script, probeLog: join(root, "probes.log") };
}

test("a turn does not wait for another session's worker to boot", async () => {
  // Spawning used to run inside the manager lock, so a second session's turn
  // waited for the first session's auth probe, relay bind, and process start.
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-boot-")));
  const { script, probeLog } = await writeSlowProbeWorker(root);

  const turn = (sessionId: string, extra: Record<string, string> = {}) =>
    runClaudeRequest({
      sessionId,
      model: "sonnet",
      cwd: root,
      frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: sessionId }] } }],
      systemPrompt: "system",
      manifest: [],
      extraBody: { tools: [] },
      env: { PI_CLAUDE_CODE_COMMAND: script, PROBE_LOG: probeLog, ...extra },
      timeoutMs: 10_000,
    });

  const probes = async () => (await readFile(probeLog, "utf8").catch(() => "")).trim().split("\n").filter(Boolean).length;

  let booting = true;
  const slowStarted = Date.now();
  const slow = turn("slow-session", { AUTH_DELAY_MS: "3000" }).finally(() => (booting = false));

  try {
    // Wait until the slow session is inside its spawn, not merely queued.
    for (let attempt = 0; attempt < 500 && (await probes()) === 0; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.equal(await probes(), 1, "the slow session reached its auth probe");
    assert.equal(pendingSpawnCount(), 1, "the booting session holds a reserved slot");

    const quickStarted = Date.now();
    await turn("quick-session");
    const quickElapsed = Date.now() - quickStarted;

    // The elapsed bound states the claim: under the old code this turn could
    // not start its own spawn until the other session's three-second auth probe
    // returned. The ordering check corroborates it, but on its own it is weaker —
    // a blocked turn can also end just after the other turn does.
    assert.ok(
      quickElapsed < 2_000,
      `the second session's turn took ${quickElapsed}ms; it waited for the first session to boot`,
    );
    assert.ok(booting, "the second turn finished while the first turn was still running");

    const result = await slow;
    assert.equal(result.message.content.at(0)?.type, "text");
    assert.ok(Date.now() - slowStarted >= 3_000, "the slow probe actually delayed that spawn");
    assert.equal(pendingSpawnCount(), 0, "the reservation is released when the worker registers");
    assert.equal(cachedClaudeProcessCount(), 2, "a reserved slot is not a leaked slot");
  } finally {
    // A failed assertion above must not leave this turn's rejection unhandled.
    await Promise.allSettled([slow]);
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("a session closed while its worker boots does not cache that worker", async () => {
  // A cold spawn runs outside the manager lock, so a close used to run entirely
  // between the reservation and the registration, find nothing to close, and
  // then let the worker be cached for a session whose cleanup had already run:
  // a live child and its listening relay with no owner.
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-close-boot-")));
  const { script, probeLog } = await writeSlowProbeWorker(root);
  const processLog = join(root, "processes.log");

  const turn = runClaudeRequest({
    sessionId: "closed-session",
    model: "sonnet",
    cwd: root,
    frames: [{ type: "user", message: { role: "user", content: [{ type: "text", text: "hello" }] } }],
    systemPrompt: "system",
    manifest: [],
    extraBody: { tools: [] },
    env: { PI_CLAUDE_CODE_COMMAND: script, PROBE_LOG: probeLog, AUTH_DELAY_MS: "1200", PROCESS_LOG: processLog },
    timeoutMs: 10_000,
  });

  const alive = (pid: number) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };
  const spawned = async () =>
    (await readFile(processLog, "utf8").catch(() => "")).trim().split("\n").filter(Boolean).map(Number);

  try {
    for (let attempt = 0; attempt < 500 && (await readFile(probeLog, "utf8").catch(() => "")) === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.equal(pendingSpawnCount(), 1, "the session is still booting when it closes");

    // Close the session while the child is booting, as session cleanup can.
    await closeClaudeProcesses("closed-session");
    assert.equal(pendingSpawnCount(), 1, "a booting child keeps its reserved slot until it lands");

    const result = await turn;
    assert.equal(result.message.content.at(0)?.type, "text", "the in-flight turn still completes");
    assert.equal(pendingSpawnCount(), 0, "the reservation is released at registration");
    assert.equal(cachedClaudeProcessCount(), 0, "a worker is not cached for a session that closed");

    const [child] = await spawned();
    assert.ok(child, "the worker was spawned");
    let gone = false;
    for (let attempt = 0; attempt < 200 && !gone; attempt += 1) {
      gone = !alive(child!);
      if (!gone) await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.ok(gone, "the worker that landed after the close is shut down, not left running");
  } finally {
    await closeClaudeProcesses();
    await rm(root, { recursive: true, force: true });
  }
});

test("dead cached sessions are the ones without a live worker", () => {
  const cache = new Map<string, { isAlive(): boolean }>([
    ["dead", { isAlive: () => false }],
    ["alive", { isAlive: () => true }],
  ]);
  assert.deepEqual(deadCachedSessions(cache), ["dead"]);
  assert.deepEqual(deadCachedSessions(new Map()), []);
});

test("a warm worker that forgot Pi's history is retried on a fresh one", async () => {
  // Claude Code 2.1.345 does not carry a conversation across stdin messages here:
  // a follow-up on a warm worker arrives with only the newest user turn. The relay
  // refuses to guess at that point, and nothing reached the upstream API, so the
  // turn must replay on a fresh worker instead of failing in front of the user.
  const upstreamBodies: string[] = [];
  const upstream = http.createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    upstreamBodies.push(body);
    response.writeHead(200, { "content-type": "text/event-stream", "request-id": "req_forget" });
    const usage = { input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
    const events = [
      { type: "message_start", message: { id: "m_forget", role: "assistant", content: [], usage } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn" }, usage },
      { type: "message_stop" },
    ];
    response.end(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""));
  });
  await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
  const port = (upstream.address() as { port: number }).port;

  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-claude-code-forget-")));
  const processLog = join(root, "processes.log");
  const executable = join(root, "forgetful-claude.mjs");
  await writeFile(
    executable,
    `#!/usr/bin/env node
import { appendFileSync } from "node:fs";
import readline from "node:readline";
if (process.argv.includes("auth") && process.argv.includes("status")) {
  console.log(JSON.stringify({loggedIn: true, authMethod: "claude.ai", subscriptionType: "max"}));
  process.exit(0);
}
if (process.env.PROCESS_LOG) appendFileSync(process.env.PROCESS_LOG, process.pid + "\\n");
const seen = [];
const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of input) {
  const frame = JSON.parse(line);
  if (frame.message) seen.push(frame.message);
  if (frame.shouldQuery === false) {
    console.log(JSON.stringify({type: "result", num_turns: 0}));
    continue;
  }
  if (frame.type !== "user") continue;
  // Only what this process was told: a warm worker here has no earlier turns.
  const response = await fetch(process.env.ANTHROPIC_BASE_URL + "/v1/messages", {
    method: "POST",
    headers: {"content-type": "application/json"},
    body: JSON.stringify({model: "claude-sonnet-4-5-20250929", max_tokens: 1024, messages: seen}),
  });
  await response.text();
  // A queried turn ends this process's view: the next turn starts from what it is told again.
  seen.length = 0;
  // Claude Code reports a refused request as a failed turn instead of inventing content.
  if (response.status !== 200) {
    console.log(JSON.stringify({type: "result", subtype: "error_during_execution", is_error: true}));
    continue;
  }
  const usage = {input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0};
  console.log(JSON.stringify({type: "stream_event", event: {type: "message_stop"}}));
  console.log(JSON.stringify({type: "assistant", message: {id: "m_forget", role: "assistant", content: [{type: "text", text: "ok"}], stop_reason: "end_turn", usage}}));
  console.log(JSON.stringify({type: "result", subtype: "success", is_error: false, usage}));
}
`,
    "utf8",
  );
  await chmod(executable, 0o755);

  const model = "claude-sonnet-4-5-20250929";
  const usage = { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
  const user = (text: string, timestamp: number): Message => ({ role: "user", content: text, timestamp });
  const reply = (timestamp: number): Message => ({
    role: "assistant", provider: "claude-code", api: "claude-code-stream-json", model,
    content: [{ type: "text", text: "ok" }], usage, stopReason: "stop", timestamp,
  });
  const turn = (messages: Message[]) => runClaudeRequest({
    sessionId: "forgetful",
    model,
    cwd: root,
    frames: prepareFrames(messages),
    systemPrompt: "system",
    manifest: [],
    extraBody: { tools: [] },
    env: { PI_CLAUDE_CODE_COMMAND: executable, PROCESS_LOG: processLog },
    upstreamUrl: `http://127.0.0.1:${port}`,
    timeoutMs: 10_000,
  });

  try {
    await turn([user("one", 0)]);
    assert.equal(cachedClaudeProcessCount(), 1);
    await turn([user("one", 0), reply(1), user("two", 2)]);
    assert.equal((await readFile(processLog, "utf8")).trim().split("\n").length, 2, "the retry booted a fresh worker");
    assert.equal(upstreamBodies.length, 2);
    assert.deepEqual(
      (JSON.parse(upstreamBodies[1]!) as { messages: Array<{ role: string }> }).messages.map((message) => message.role),
      ["user", "assistant", "user"],
      "the retried turn carried Pi's full history",
    );
  } finally {
    await closeClaudeProcesses();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
    await rm(root, { recursive: true, force: true });
  }
});

test("keeps four breakpoints when Pi history follows Claude Code's marked system tail", () => {
  const marker = { type: "ephemeral", ttl: "1h" };
  const canonical = [
    { role: "user", content: [text("q0")] },
    { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "mcp__pi__bash", input: { cache_control: "no-store" } }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "r" }] },
  ];
  const body = {
    system: [text("billing"), { ...text("identity"), cache_control: marker }, { ...text("prompt"), cache_control: marker }],
    tools: [{ name: "mcp__pi__bash", input_schema: { type: "object" }, cache_control: marker }],
    messages: [
      canonical[0],
      { role: "system", content: [{ ...text("environment"), cache_control: marker }] },
      canonical[1],
      canonical[2],
      { role: "system", content: [{ ...text("date"), cache_control: marker }, text("nudge")] },
    ],
  };
  const out = JSON.parse(
    rewriteInitialRequest(Buffer.from(JSON.stringify(body)), framesFor(canonical), undefined, [
      { beforeAssistant: null, content: [text("Updated system prompt section")] },
    ]).toString("utf8"),
  ) as { messages: Array<{ role: string; content: Block[] }> };
  const markers = JSON.stringify(out).split('"cache_control":{').length - 1;
  assert.ok(markers <= 4, `found ${markers} cache_control markers`);
  assert.ok(out.messages[1]!.content[0]!.cache_control, "environment keeps its marker");
  // #35: the final breakpoint sits on the newest non-system message, not a trailing system message.
  assert.ok(out.messages.findLast((message) => message.role !== "system")!.content.at(-1)!.cache_control, "newest non-system message is marked");
  const call = out.messages.find((message) => message.role === "assistant")!.content[0] as { input: Block };
  assert.deepEqual(call.input, { cache_control: "no-store" }, "a tool argument named cache_control is kept");
});

test("reports a transient upstream stream error as retryable and keeps others non-retryable", async () => {
  // Anthropic answers 200, starts streaming, then sends an error event instead of message_stop.
  const streamError = (type: string, message: string) =>
    failingUpstreamTurn(async (request, response) => {
      for await (const _chunk of request);
      response.writeHead(200, { "content-type": "text/event-stream" });
      const usage = { input_tokens: 2, output_tokens: 0 };
      response.write(
        `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "m1", role: "assistant", content: [], usage } })}\n\n`,
      );
      response.end(`event: error\ndata: ${JSON.stringify({ type: "error", error: { type, message } })}\n\n`);
    });

  const apiError = await streamError("api_error", "Unable to complete this request right now. Please try again.");
  assert.match(apiError.message, /upstream server error \(status 200, capture incomplete/);
  assert.match(apiError.message, /upstream said: api_error: Unable to complete this request/);
  assert.equal(apiError.retryable, true);

  const overloaded = await streamError("overloaded_error", "Overloaded");
  assert.match(overloaded.message, /upstream server error \(status 200/);
  assert.equal(overloaded.retryable, true);

  const invalid = await streamError("invalid_request_error", "bad request");
  assert.match(invalid.message, /Incomplete Claude Code upstream response \(status 200.*upstream said: invalid_request_error: bad request/);
  assert.equal(invalid.retryable, false);
});
