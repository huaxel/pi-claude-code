# Architecture

This document explains how pi-claude-code works internally. For installation
and usage, see [README.md](README.md).

## Overview

The extension registers a Pi provider that routes all Claude model
communication through the official Claude Code CLI. It talks to Claude Code
through Claude Code's native `stream-json` protocol and translates streamed
responses back into Pi's message format.

Pi remains responsible for conversation history, approvals, compaction, and tool
execution. The extension exposes Pi's tools to Claude Code through an inert MCP
inventory. Claude can request a tool, but Claude Code cannot execute it; the
request is returned to Pi instead.

Optional named profiles in `~/.pi/agent/claude-code.json` (or the
`PI_CLAUDE_CODE_PROFILES` override) register extra `claude-code-<name>`
providers, each pinned to its own absolute `CLAUDE_CONFIG_DIR` and model
catalog. Named profiles ignore shell-wide Claude Code OAuth tokens and skip
profiles whose directory does not exist.

## Authentication

Claude Code owns and stores its credentials. The extension does not read its
credential files, refresh its tokens, or persist them. Authenticated request
headers do pass transiently through the local turn relay described below.

The provider has an ambient API-key-style auth method without a login flow. Its
`check()` runs `claude auth status` and reports the provider as configured only
when Claude Code is installed and logged in, so Pi hides the models otherwise.
Pi awaits this check before startup finishes and runs it several times while
starting, so `check()` goes through a stale-while-revalidate cache
(`src/status-cache.ts`). Concurrent checks share one `claude auth status`
process. A logged-in result is saved to `<agent dir>/cache/claude-code-status.json`
(only the logged-in flag and plan, never credentials), and the next start
answers from it without waiting for Claude Code. On `session_start` the
extension runs the real check in the background; if the result differs from
what Pi was told, it calls `modelRegistry.refresh()` for the provider so the
models appear or disappear without a restart. A saved logged-out status is not
trusted, so a new login is picked up on the next start. Requests resolve to a
placeholder key. It reports Claude
subscription logins as OAuth-shaped auth so that Pi labels list-price accounting
as a subscription. The provider also declares an `oauth` method, marked
`isSubscription`, only so Pi's subscription-aware UI works. Its `login()` never
starts a flow; it tells the user to run `claude auth login`.

Claude Code child processes do not inherit `ANTHROPIC_API_KEY`. The parent
environment is unchanged. Inherited auth-token, proxy, Bedrock, Vertex, and
Foundry overrides are still rejected to avoid silently changing authentication
or billing.

## Output budget

Requests use the catalog's output-token limit unless the caller supplies
`maxTokens`. This keeps Claude Code's limit aligned with the one Pi uses to
recognize truncated turns.

## Usage-credit guard

Claude Code emits a `rate_limit_event` for each turn. If it reports
`isUsingOverage`, the response was charged to usage credits rather than plan
limits, and the turn fails with a non-retryable `Claude Code billing` error
unless `PI_CLAUDE_CODE_ALLOW_USAGE_CREDITS` is set. Upstream rejections that
ask for usage credits (for example third-party app classification) are
rewritten into the same kind of error. The latest rate-limit status is attached
to the assistant message as a `claude-code.rate-limit` diagnostic. A plan-limit
HTTP 429 includes a reset wait when Claude Code or the upstream response
reports a future reset. The hint does not change Pi's retry policy. An exhausted
plan window reported by Claude Code is worded as `Claude quota exceeded — rate
limit ...` so fallback chains recognize it, while remaining non-retryable for
Pi's retry classifier. Rate-limit events are also forwarded to Pi's `onResponse`
hook as `anthropic-ratelimit-unified-*` headers (HTTP 200, with rejection in the
header), so quota and footer extensions built for the built-in Anthropic provider
work unchanged.

## Working directory

Claude Code tells the model the directory it was started in. Pi does not pass
the session cwd to providers, so each request reads it from the `cwd` section
of Pi's structured system prompt and starts Claude Code there. This keeps
sessions created with `createAgentSession({ cwd })` in one Pi process in their
own directories. The section is read by name, so `<cwd>` text elsewhere in the
prompt is ignored. Without the section, or when it does not name an existing
absolute directory, workers use Pi's process cwd; an unusable section adds a
`claude-code.cwd-fallback` diagnostic to the assistant message.

## Process reuse

Linear conversations may reuse a warm Claude Code process. Only exact linear
continuations reuse one. Branches, edits, configuration changes, errors, and
tool-use boundaries fall back to a fresh process, which replays Pi's full
conversation. After a tool-use turn discards its tainted worker, a clean
replacement is pre-warmed (booted and pre-replayed) in the background while Pi
executes the tool, so the follow-up turn sends only the new tool result. At most
two processes (cached and pre-warming combined) are retained, and an idle
process is closed after the one-hour prompt-cache lifetime it sits in front of.
Conversation workers use the shared Pi agent runtime for process launch,
JSON-lines writes, bounded stderr diagnostics, bounded stdout frames, and
cooperative shutdown (stdin EOF, then SIGTERM so Claude Code can flush telemetry,
then SIGKILL). Each cooperative phase gets 2 s, so a worker that ignores both is
gone in about 4 s. A failure diagnostic waits for the worker's own exit, bounded,
instead of stopping it: stopping would report the diagnostic's own SIGTERM and
drop the exit code and stderr tail that explain the failure. Cancellation and
failed turns skip both cooperative phases and terminate the worker immediately.
Claude-specific command shims, transcript replay, the relay, and tool execution
policy stay in this extension. Auth and discovery keep their existing launchers.

A worker whose child has exited is dropped from the cache before an eviction
victim is chosen, so a dead entry cannot make eviction close a live worker of
another session.

A relay stays disarmed until a turn arms it. A pre-warmed worker's relay is
listening long before its first turn, and a request arriving then would
otherwise be forwarded without the rewriting, betas or Pi headers a turn
applies, and charged without any turn reading the response.

Eviction releases the slot under the manager lock and closes the worker after
the lock is released, so a turn never waits on another worker's shutdown (stdin
EOF, then a SIGTERM grace period). Spawning also happens outside that lock: the
lock only reserves a slot, and the child boots (auth probe, relay bind, process
start) without it, so another session's turn is not delayed by a spawn. A
reserved slot counts toward the two-worker cap while the child boots, so
concurrent spawns cannot overfill the cache, and a second concurrent request for
the same session gets a one-shot process instead of a second cached worker, as it
does when the cached worker is busy.

Because a booting child is not in the cache yet, closing its session cannot close
it. The reservation is therefore marked abandoned instead: the worker that lands
is not cached, and the turn that holds it closes it when it finishes. Without
that mark, a close that ran during the boot would return having closed nothing
and the worker would then be cached for a session whose cleanup had already run,
leaving a child and its listening relay with no owner. Eviction also cannot free
a reserved slot — it belongs to a child that is already booting — so eviction is
skipped when reservations alone fill the cap, rather than closing a warm worker
of another session for a slot that stays unavailable.

Cold spawns are no longer serialized, which is the point of the change and also
its cost: a burst of sessions starting at once starts that many children, bounded
by the host rather than by the two-worker cache. Retained workers stay capped at
two; the burst is transient and each child is closed when its turn ends.

Closing a worker always closes its relay, even when the child has already exited
and `stdin.end()` throws: a relay left listening keeps Pi's process alive after
the session ends. A cached worker whose child died is dropped and closed at the
next eviction instead of occupying a slot.

## Local turn relay

Each Claude Code worker receives an `ANTHROPIC_BASE_URL` that points to a
random, loopback-only HTTP route owned by this extension. The relay forwards to
`https://api.anthropic.com` unless `PI_CLAUDE_CODE_UPSTREAM_URL` names another
HTTPS or loopback HTTP upstream, for example a local context-compression
gateway. Claude Code still authenticates with its own login; the relay adds
only an allowlist of Pi metadata headers (`x-bili-plugin*`, `x-session-id`,
`x-request-id`) and never replaces a header Claude Code sent.

The relay exists because Pi, rather than Claude Code, owns the agent loop and
tool execution. In particular, it:

- forwards exactly one Anthropic Messages request for each Pi turn and rejects
  additional native recovery attempts. Claude Code can otherwise issue another
  generation after an inert MCP tool call, even with one turn and HTTP retries
  disabled;
- captures and streams the first upstream response before Claude Code processes
  it, preserving signed thinking, tool arguments, usage, and the native stop
  reason. This lets Pi retain a valid tool request even when Claude Code later
  reports an `error_max_turns` boundary or a synthetic recovery error;
- rebuilds every user message from Pi's own history. Claude Code adds
  reminders to user messages and tool results (auto-memory, CLAUDE.md, the
  account email, attachments). The relay matches Pi's blocks to Claude Code's
  in order and drops the rest. It keeps Claude Code's copies of images, because
  it may have downscaled them and added a note on how to map coordinates back
  to the original. Images pruned by Claude Code's oldest-first media limit
  stay pruned, with a placeholder if a user message would otherwise be empty.
  Workers disable auto-memory, CLAUDE.md loading, attachments,
  and the silent-turn reminder. If a request no longer
  lines up with Pi's history, the turn fails rather than sending a guess. A warm
  worker is only trusted to carry its own context: when its follow-up arrives
  without Pi's history, that refusal happens before anything is forwarded, so
  the turn replays once on a fresh worker instead of failing in front of the
  user;
- relies on replayed assistant frames carrying the model that answered
  (`responseModel`, recorded from `message_start`, else Pi's stored
  `message.model`). Claude Code drops signed thinking from replayed turns it
  cannot attribute to the running model (no tag, `default`, or another
  model), so without the tag every step re-reasons from scratch. Because the
  tag passes that filter, `prepareMessages` is the only guard against
  replaying another model's signatures. Symptom if a future Claude Code
  changes this: requests carry no thinking in their history and runs take
  more, smaller steps;
- records Claude Code's initial native system messages (environment, date),
  then restores their stable layout during full-history replay. The capture is
  restored only when the forwarded request carries a system role anyway — Pi's
  native injections, or a system message the request arrived with — because
  Haiku 4.5 can emit a reminder on the first turn and reject that role on a
  plain follow-up. Withholding the capture withholds the previous-query marker
  too: the marker aligns a restored prefix, and there is none to align, so the
  body keeps Claude Code's own layout. When the date changes during a session,
  it moves the newest date reminder to the end of the request and drops older
  ones, so warm and fresh turns share a prefix. It also adjusts cache
  breakpoints so tool rounds do not continually invalidate the prompt-cache
  prefix, keeps the final breakpoint off trailing system messages, and enforces
  the four-breakpoint limit across the request by dropping the markers that
  cache the least — old message boundaries first, then duplicate system
  markers, never the tool schemas;
- injects supported mid-conversation tool additions and removals at their
  original assistant boundaries and adds the corresponding Anthropic beta
  header; and
- ties cancellation to the active upstream socket as well as the Claude Code
  process.

## Request trace

Setting `PI_CLAUDE_CODE_TRACE_DIR` makes each turn append one JSON line to an
owner-only file in that directory. A line holds the request as Claude Code sent
it and as the relay forwarded it — model, top-level keys, system blocks and
length, tool count, one digest per message, cumulative prefix digests, and the
position and TTL of every `cache_control` marker — plus response status, request
id, token usage, and the relay outcome. Message text, tool arguments, file
contents and credentials never reach the file, and a failure is stored as a kind
plus a digest rather than as text, because a failure message can quote an
upstream error body or the tail of Claude Code's stderr.

Digests are HMACs under a random key created beside the traces (`trace.key`,
owner-only). An unkeyed digest of a short message can be confirmed offline by
hashing guesses, so the key keeps a shared trace from proving what a message
said. Digests stay comparable within one directory, which is all the diagnosis
needs; sharing the key along with the traces restores that correlation.

Prefix digests are chained rather than recomputed per position, so the cost is
linear in the history instead of quadratic on the request path. Each turn is
queued for writing and a session's cleanup flushes the queue, so the last turn —
often the failing one — is not lost at exit. `npm run trace:report -- <dir>`
reads a directory back and prints, per session, how much of the prompt the cache
served, which turn first changed history instead of appending to it, and where
cache breakpoints moved.

## Cache-rewrite warning

Pi's history is append-only in normal use, so each turn should begin with every
message of the previous turn. The extension compares consecutive turns of a
session and reports a `claude-code.cache-rewrite` diagnostic when the history
was rewritten instead: the messages no longer match from some position that is
not the start of the conversation, and this turn read back less of the cache
than the previous turn had cached. The miss test matters — a rewrite in the
middle of a long history still hits the prefix before it, so a turn reads a lot
and writes little; comparing reads against writes would only catch a cold cache,
which is what a five-minute expiry looks like. An append, a shortened history
that is still a prefix (abort, branch, revert) and a wholesale replacement
(compaction) never qualify, and the warning waits for two consecutive such turns,
so a single branch or edit does not trigger it. It is emitted once per session
and re-arms after ten appended turns, so a later episode is reported too.

Comparing costs something, because it runs on every turn before the reply
returns: re-serializing a thousand messages took about 160 ms per turn and two
thousand about 240 ms, which is real latency for a diagnostic that usually stays
silent. Digests are therefore memoized per message object, so each message is
serialized once and a later turn pays only for the messages it added — 0.37 ms
per turn on a two-thousand-turn replay instead of 31 ms. Pi replaces a message it
edits with a new object, which is digested afresh; a content change made in place
on an object seen before would be missed, and the growth rule below already
excludes in-place edits from the warning.

Messages are compared by what they contribute to the request. Fields Pi may
update on a stored message without changing the prompt — `timestamp`, `usage`,
`cost`, `diagnostics`, `responseId`, `durationMs`, and the message's
`provider`/`api`/`model` identity — are ignored, and the comparison is
order-independent, so an annotation or a cost recomputation is not a rewrite.
Those names are ignored only at the top level of a message: a tool argument
called `model` or `timestamp` is content, and dropping it would hide a change.
The comparison also requires the history to have grown: an edit replaces the
last message and resends the same count, while a leaked message is followed by
the reply and the next prompt. Rewrites the extension itself makes on the wire
(the date reminder, media pruning, replay) are invisible here because the
warning observes Pi's messages, not the rendered request.

The diagnostic's `details` carry the first changed message index, the message
count, how many messages were dropped, and the cache read/write totals, plus a
`summary` sentence. This is what an extension that injects a message into each
request without persisting it looks like from the worker's side: the message
reaches the request every turn and history never keeps it, so the prompt cache
cannot be reused from that point.

The thresholds are heuristics, so generated tests check the guarantees that must
hold for any cache numbers rather than one scenario each: an append, an edit, a
branch or revert, a compaction, or a bookkeeping-only update never warns; a turn
that reads back what the previous turn cached never warns; a warm-prefix rewrite
is reported once, naming the true first changed index and the real number of
dropped messages; nothing warns below the cache floor; and a healthy stretch
re-arms a later episode. Mutation evidence: restoring the reads-against-writes
gate, raising the tolerance until it never misses, and dropping the bookkeeping
fields each fail a different one of those.

The miss threshold was also checked against real traffic rather than reasoned
about. Replaying every recorded Claude Code turn on one machine — 2,687 of the
2,722 in 48 sessions, the remainder beyond a per-session cap — through the
warning produced no warning, while the miss test on its own was satisfied on 544
of the 2,613 warm turns (21%). So what keeps the warning quiet on real traffic is
the divergence test, not the tolerance: a 256-token tolerance is loose enough
that cache expiry alone trips it on one turn in five, and it is the requirement
that the history also failed to extend that makes the combination rare. That
replay followed one branch per session, so it cannot exhibit a rewrite at all;
the divergence side on real data is still unobserved, and
`npm run trace:report` is the instrument for it. The report replays this warning's own rule and thresholds over a recorded
trace and names the turns it would have reported — a prediction rather than the
warning's own output, because a trace holds the bodies that reached the wire
while the warning compares Pi's messages with bookkeeping fields stripped.

## Stored replay data

When Pi's assistant message can reproduce the exact serialized native blocks,
the extension stores a hash instead of another copy of those blocks. It also
records the native model and whether tool calls need Claude's direct-caller
marker. On replay, the hash must match before signed thinking is reused. If
exact reconstruction is not possible, the extension keeps the full native
carrier. Existing full carriers remain readable; no sessions are rewritten.

## Tool schemas

Tool schemas are normalized for Claude Code. Nullable variants are simplified.
Top-level `oneOf`, `allOf`, and `anyOf` branches are flattened into one object
schema, and a constraint note is prepended to the tool description so the model
still sees the branch rules. Flattening follows local `$defs`/`definitions`
references and recurses into a branch that is itself a combinator, because
reading only a branch's direct `properties` dropped those parameters while the
note still promised them. `required` is merged from `allOf` (every branch
applies) but not from `oneOf`/`anyOf` (one branch is chosen). Combinators inside
a property schema are preserved as written, and recursion is depth-bounded so a
recursive definition terminates. Claude Code's claude.ai MCP servers are
disabled, and the MCP description limit is raised to 16 KiB so long Pi tool
descriptions survive intact.

Tool names outside `[A-Za-z0-9_-]{1,50}` get a stable alias in Claude Code's
inventory and history. Pi receives calls under the original tool name. A tool
call whose name Claude Code re-cased or emitted without the `mcp__pi__` prefix
resolves to the declared tool when the match is unique, and replay rewrites it
to the declared native name. Unknown names pass through to Pi's normal "tool
not found" recovery, and a throw from Pi's stream consumer surfaces unchanged.

Exact mid-conversation tool additions and removals, including prompt-cache
preservation, work only on supported models. Other cases fall back to the
current tool state and may lose prompt-cache reuse.

## Verifying against Claude Code

Much of this extension depends on behavior Claude Code does not document: the
flags we pass, stream-json framing, the request body the relay rewrites, and the
events we translate. `tests/contract-claude.test.ts` pins those against the
binary installed on the machine, using a stub upstream so the checks never spend
quota. They are opt-in because they need a logged-in `claude` on `PATH`:

```sh
PI_CLAUDE_CODE_CONTRACT=1 npm test
```

Run them after upgrading Claude Code to see which assumption broke instead of
discovering it mid-session.

The sources and tests run under Node's default type stripping, with no
`--experimental-transform-types`: Node 26 removed that flag, and the strip-only
mode rejects the syntax it used to allow. Constructor parameter properties
(`constructor(private readonly x: T)`) are therefore written as an explicit field
and an assignment. Adding one back breaks `npm test` on current Node, so the
suite is run on both the project's Node 22/24 and current Node to keep this
honest.
