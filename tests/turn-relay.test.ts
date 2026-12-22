import assert from "node:assert/strict";
import * as http from "node:http";
import httpModule from "node:http";
import { syncBuiltinESMExports } from "node:module";
import * as net from "node:net";
import test from "node:test";
import { describeFailure, TurnRelay } from "../src/turn-relay.ts";

function listen(server: http.Server): Promise<number> {
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("missing address");
      resolve(address.port);
    });
  });
}

test("relays one upstream Messages request and captures its SSE response", async () => {
  const upstreamBodies: string[] = [];
  const upstreamBetas: string[] = [];
  const upstream = http.createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    upstreamBodies.push(body);
    upstreamBetas.push(String(request.headers["anthropic-beta"] ?? ""));
    response.writeHead(200, { "content-type": "text/event-stream", "request-id": "req_test" });
    const usage = {
      input_tokens: 2,
      output_tokens: 1,
      cache_read_input_tokens: 0,
      cache_creation_input_tokens: 0,
    };
    const events = [
      { type: "message_start", message: { id: "m1", role: "assistant", content: [], usage } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hello" } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn" }, usage },
      { type: "message_stop" },
    ];
    response.end(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""));
  });
  const upstreamPort = await listen(upstream);
  const observed: string[] = [];
  const relay = new TurnRelay(
    `http://127.0.0.1:${upstreamPort}`,
    5_000,
    (event) => observed.push(event.type),
    (body) => Buffer.from(JSON.stringify({ ...JSON.parse(body.toString("utf8")), rewritten: true })),
    ["native-tools-test"],
  );

  try {
    const baseUrl = await relay.start();
    // A relay starts disarmed, so the test arms its turn the way a real one does.
    relay.beginTurn((event) => observed.push(event.type), (body) =>
      Buffer.from(JSON.stringify({ ...JSON.parse(body.toString("utf8")), rewritten: true })),
    ["native-tools-test"]);
    const first = await fetch(`${baseUrl}/v1/messages`, {
      method: "POST",
      headers: { "anthropic-beta": "existing-test" },
      body: "{}",
    });
    assert.equal(first.status, 200);
    await first.text();
    const second = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" });
    assert.equal(second.status, 400);
    await relay.settled();

    assert.equal(upstreamBodies.length, 1);
    assert.deepEqual(JSON.parse(upstreamBodies[0]!), { rewritten: true });
    assert.deepEqual(JSON.parse(relay.originalRequestBody!.toString("utf8")), {});
    assert.equal(upstreamBetas[0], "existing-test,native-tools-test");
    assert.equal(relay.used, true);
    assert.equal(relay.denied, 1);
    assert.equal(relay.capture.complete, true);
    assert.equal(relay.capture.message?.content[0]?.type, "text");
    assert.equal((relay.capture.message?.content[0] as { text: string }).text, "hello");
    assert.equal(relay.requestId, "req_test");
    assert.deepEqual(observed.at(-1), "message_stop");

    relay.finishTurn();
    const nextObserved: string[] = [];
    relay.beginTurn((event) => nextObserved.push(event.type));
    const next = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: '{"turn":2}' });
    assert.equal(next.status, 200);
    await next.text();
    await relay.settled();
    assert.equal(upstreamBodies.length, 2);
    assert.deepEqual(JSON.parse(upstreamBodies[1]!), { turn: 2 });
    assert.equal(relay.denied, 0);
    assert.equal(relay.capture.complete, true);
    assert.equal(nextObserved.at(-1), "message_stop");
  } finally {
    await relay.close();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("forwards only allowlisted Pi metadata headers and never overrides Claude Code's headers", async () => {
  const seen: http.IncomingHttpHeaders[] = [];
  const upstream = http.createServer(async (request, response) => {
    for await (const _chunk of request);
    seen.push(request.headers);
    response.writeHead(200, { "content-type": "text/event-stream" });
    response.end(`data: ${JSON.stringify({ type: "message_stop" })}\n\n`);
  });
  const upstreamPort = await listen(upstream);
  // A path prefix on the upstream, as a local gateway lane such as `/bili/https://api.anthropic.com` uses.
  const relay = new TurnRelay(`http://127.0.0.1:${upstreamPort}/gateway/https://api.anthropic.com`, 5_000);
  const paths: string[] = [];
  upstream.prependListener("request", (request) => paths.push(request.url ?? ""));

  try {
    const baseUrl = await relay.start();
    relay.beginTurn(undefined, undefined, [], {
      "x-bili-plugin-conversation": "pi-session-1",
      "X-Bili-Plugin": "pi",
      "x-request-id": "from-pi",
      "x-claude-code-session-id": "must-not-leak",
      "x-api-key": "must-not-leak",
      "x-auth-token": "must-not-leak",
      "x-goog-api-key": "must-not-leak",
      "x-stainless-os": "must-not-leak",
      "x-bili-plugin-model": null,
      authorization: "Bearer must-not-leak",
      "anthropic-version": "must-not-leak",
    });
    const response = await fetch(`${baseUrl}/v1/messages`, {
      method: "POST",
      // x-request-id is forwardable, so this pins the no-override rule.
      headers: { authorization: "Bearer from-claude-code", "x-request-id": "from-claude-code" },
      body: "{}",
    });
    assert.equal(response.status, 200);
    await response.text();
    await relay.settled();

    assert.equal(paths[0], "/gateway/https://api.anthropic.com/v1/messages");
    const headers = seen[0]!;
    assert.equal(headers["x-bili-plugin-conversation"], "pi-session-1");
    assert.equal(headers["x-bili-plugin"], "pi");
    assert.equal(headers.authorization, "Bearer from-claude-code");
    assert.equal(headers["x-request-id"], "from-claude-code");
    for (const name of ["x-claude-code-session-id", "x-api-key", "x-auth-token", "x-goog-api-key", "x-stainless-os", "x-bili-plugin-model", "anthropic-version"]) {
      assert.equal(headers[name], undefined, name);
    }

    // A later turn without Pi headers forwards none.
    relay.finishTurn();
    relay.beginTurn();
    const next = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" });
    await next.text();
    await relay.settled();
    assert.equal(seen[1]!["x-bili-plugin-conversation"], undefined);
  } finally {
    await relay.close();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("surfaces an error event from an otherwise successful SSE stream", async () => {
  const upstream = http.createServer(async (request, response) => {
    for await (const _chunk of request);
    response.writeHead(200, { "content-type": "text/event-stream" });
    const usage = { input_tokens: 2, output_tokens: 0 };
    response.end(
      [
        `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "m1", role: "assistant", content: [], usage } })}\n\n`,
        `event: error\ndata: ${JSON.stringify({ type: "error", error: { type: "overloaded_error", message: "Overloaded" } })}\n\n`,
      ].join(""),
    );
  });
  const upstreamPort = await listen(upstream);
  const relay = new TurnRelay(`http://127.0.0.1:${upstreamPort}`, 5_000);

  try {
    const baseUrl = await relay.start();
    relay.beginTurn();
    const response = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" });
    assert.equal(response.status, 200);
    await response.text();
    await relay.settled();

    assert.equal(relay.capture.complete, false);
    assert.equal(relay.errorText(), "overloaded_error: Overloaded");
  } finally {
    await relay.close();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("describes relay failures with their error code and nested errors", () => {
  const refused = Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:1"), { code: "ECONNREFUSED" });
  assert.equal(describeFailure(refused), "Error: connect ECONNREFUSED 127.0.0.1:1");
  const timeout = Object.assign(new Error("connect ETIMEDOUT 10.0.0.1:443"), { code: "ETIMEDOUT" });
  const every = Object.assign(new AggregateError([refused, timeout]), { code: "ETIMEDOUT" });
  assert.equal(
    describeFailure(every),
    "AggregateError (ETIMEDOUT) [Error: connect ECONNREFUSED 127.0.0.1:1; Error: connect ETIMEDOUT 10.0.0.1:443]",
  );
  assert.equal(describeFailure(Object.assign(new Error(""), { code: "ECONNRESET" })), "Error (ECONNRESET)");
  assert.equal(describeFailure("nope"), "UnknownError");
});

test("reuses one upstream connection across workers without closing a newer turn", { timeout: 8_000 }, async () => {
  const connections = new Set<http.IncomingMessage["socket"]>();
  let signalSecond!: () => void;
  const secondStarted = new Promise<void>((resolve) => { signalSecond = resolve; });
  let releaseSecond!: () => void;
  const secondReleased = new Promise<void>((resolve) => { releaseSecond = resolve; });
  const upstream = http.createServer(async (request, response) => {
    connections.add(request.socket);
    let body = "";
    for await (const chunk of request) body += chunk;
    if (body === "second") {
      signalSecond();
      await secondReleased;
    }
    response.writeHead(400).end(body);
  });
  const port = await listen(upstream);
  const first = new TurnRelay(`http://127.0.0.1:${port}`);
  const second = new TurnRelay(`http://127.0.0.1:${port}`);
  const post = (base: string, body: string) => fetch(`${base}/v1/messages`, { method: "POST", body }).then((res) => res.text());
  try {
    const firstBase = await first.start();
    first.beginTurn();
    assert.equal(await post(firstBase, "first"), "first");
    await first.settled();
    const secondBase = await second.start();
    second.beginTurn();
    const pending = post(secondBase, "second");
    // Observe rejections even if an assertion fails while the turn is held.
    void pending.catch(() => {});
    await secondStarted;
    assert.equal(connections.size, 1);
    await first.close();
    releaseSecond();
    assert.equal(await pending, "second");
  } finally {
    releaseSecond();
    await Promise.all([first.close(), second.close()]);
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("gives each upstream address at least 5 s to connect", async () => {
  const defaultAttemptTimeout = net.getDefaultAutoSelectFamilyAttemptTimeout();
  const original = httpModule.request;
  const seen: unknown[] = [];
  (httpModule as { request: unknown }).request = (options: { autoSelectFamilyAttemptTimeout?: unknown }, ...rest: unknown[]) => {
    seen.push(options.autoSelectFamilyAttemptTimeout);
    return (original as (...args: unknown[]) => unknown)(options, ...rest);
  };
  syncBuiltinESMExports();
  const upstream = http.createServer(async (request, response) => {
    for await (const _chunk of request);
    response.writeHead(500).end();
  });
  const upstreamPort = await listen(upstream);
  const relay = new TurnRelay(`http://127.0.0.1:${upstreamPort}`, 5_000);
  try {
    const baseUrl = await relay.start();
    relay.beginTurn();
    await (await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" })).text();
    await relay.settled();
    assert.equal(seen[0], 5_000);

    net.setDefaultAutoSelectFamilyAttemptTimeout(10_000);
    relay.finishTurn();
    relay.beginTurn();
    await (await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" })).text();
    await relay.settled();
    assert.equal(seen[1], 10_000);
  } finally {
    net.setDefaultAutoSelectFamilyAttemptTimeout(defaultAttemptTimeout);
    (httpModule as { request: unknown }).request = original;
    syncBuiltinESMExports();
    await relay.close();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("evicts an in-flight connection on abort instead of returning it to the pool", { timeout: 8_000 }, async () => {
  const connections = new Set<http.IncomingMessage["socket"]>();
  let signalStarted!: () => void;
  const started = new Promise<void>((resolve) => { signalStarted = resolve; });
  const upstream = http.createServer(async (request, response) => {
    connections.add(request.socket);
    let body = "";
    for await (const chunk of request) body += chunk;
    if (body === "abort") signalStarted();
    else response.writeHead(400).end(body);
  });
  const port = await listen(upstream);
  const first = new TurnRelay(`http://127.0.0.1:${port}`);
  const second = new TurnRelay(`http://127.0.0.1:${port}`);
  const post = (base: string, body: string) => fetch(`${base}/v1/messages`, { method: "POST", body }).then((res) => res.text());
  try {
    const firstBase = await first.start();
    first.beginTurn();
    const pending = post(firstBase, "abort");
    const aborted = assert.rejects(pending);
    await started;
    await first.close();
    await aborted;
    assert.ok([...connections][0]?.destroyed);
    const secondBase = await second.start();
    second.beginTurn();
    assert.equal(await post(secondBase, "next"), "next");
    assert.equal(connections.size, 2);
  } finally {
    await Promise.all([first.close(), second.close()]);
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});

test("a relay refuses requests until a turn arms it", async () => {
  // A prewarmed worker's relay is listening well before its first turn. A
  // request arriving then would be forwarded without our rewriting, headers or
  // betas, and charged to the account without a turn reading it.
  let upstreamRequests = 0;
  const upstream = http.createServer(async (request, response) => {
    for await (const _chunk of request);
    upstreamRequests += 1;
    response.writeHead(200, { "content-type": "text/event-stream" });
    response.end(`data: ${JSON.stringify({ type: "message_stop" })}\n\n`);
  });
  const upstreamPort = await listen(upstream);
  const relay = new TurnRelay(`http://127.0.0.1:${upstreamPort}`, 5_000);

  try {
    const baseUrl = await relay.start();
    const early = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" });
    assert.equal(early.status, 400);
    await early.text();
    assert.equal(upstreamRequests, 0, "nothing reaches the upstream before a turn begins");
    assert.equal(relay.denied, 1);
    assert.equal(relay.used, false);

    relay.beginTurn();
    const armed = await fetch(`${baseUrl}/v1/messages`, { method: "POST", body: "{}" });
    assert.equal(armed.status, 200);
    await armed.text();
    await relay.settled();
    assert.equal(upstreamRequests, 1);
  } finally {
    await relay.close();
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
  }
});
