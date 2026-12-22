import { createHash, randomUUID } from "node:crypto";
import { constants as fsConstants, existsSync } from "node:fs";
import { access, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, dirname, extname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createInterface } from "node:readline";
import { spawn, type ChildProcess } from "node:child_process";
import { registerSessionResourceCleanup } from "@earendil-works/pi-ai";
import { FrameTooLargeError, readFrames, startAgentProcess, type AgentProcess } from "@juanbenjumea/pi-agent-runtime";
import { TurnRelay } from "./turn-relay.ts";
import { chargedToUsageCredits, quotaExceededError, usageCreditsAllowed, usageCreditsChargeError, type RateLimitInfo } from "./billing.ts";
import { envFlagEnabled } from "./env.ts";
import { flushTraces, requestTrace, usageSummary } from "./trace.ts";
import type { DiscoveredClaudeModel } from "./model-catalog.ts";
import type {
  AnthropicStreamEvent,
  NativeFrame,
  NativeMessage,
  NativeOutputEvent,
  NativeResult,
  NativeUsage,
} from "./native-types.ts";
import type { NativeSystemInjection, ToolManifestEntry } from "./transcript.ts";

export const INSTALL_HINT =
  "Claude Code is not installed. Install it with `npm install -g @anthropic-ai/claude-code` " +
  "or set PI_CLAUDE_CODE_COMMAND to the executable.";
export const LOGIN_HINT = "Claude Code is installed but not logged in. Run `claude auth login` and try again.";
/** Optional PowerShell host used to launch a configured `.ps1` Claude Code command. */
export const POWERSHELL_ENV = "PI_CLAUDE_CODE_POWERSHELL";

export interface ClaudeStatus {
  available: boolean;
  loggedIn: boolean;
  /** True when Claude Code reports a Claude Pro/Max-style subscription login. */
  subscription: boolean;
  authMethod?: string;
  plan?: string;
  detail?: string;
  command?: string;
  /**
   * Set when `claude auth status` could not be spawned, exited without a JSON
   * payload, returned unparsable JSON, or returned JSON without a boolean
   * loggedIn. A genuine logout leaves this unset.
   */
  diagnostic?: boolean;
}

export interface RunClaudeInput {
  model: string;
  /** Working directory exposed to Claude and used for Pi tool paths. */
  cwd?: string;
  frames: NativeFrame[];
  systemPrompt: string;
  manifest: ToolManifestEntry[];
  extraBody: Record<string, unknown>;
  signal?: AbortSignal;
  timeoutMs?: number;
  env?: Record<string, string | undefined>;
  upstreamUrl?: string;
  /**
   * Request headers Pi assembled for this turn (after extensions' before_provider_headers). The relay forwards
   * only the `x-` metadata headers among them, so a local gateway on the upstream path can identify the Pi session;
   * Claude Code's own authentication and API headers always win.
   */
  headers?: Record<string, string | null | undefined>;
  /** Called as soon as Claude Code reports a rate-limit window update. */
  onRateLimit?: (info: RateLimitInfo) => void;
  /** Native system messages Claude Code injected immediately after that user message. */
  initialSystemMessages?: unknown[];
  /** Pi system/tool deltas to restore at their historical assistant boundaries. */
  nativeSystemInjections?: NativeSystemInjection[];
  /** Beta features appended to Claude Code's own request header by the turn relay. */
  betas?: string[];
  onEvent?: (event: AnthropicStreamEvent) => void;
  /** Pi session whose linear continuation may reuse a warm Claude process. */
  sessionId?: string;
}

export interface RunClaudeOutput {
  message: NativeMessage;
  result: NativeResult;
  usage: NativeUsage;
  exitCode: number;
  relay: {
    upstreamRequests: number;
    blockedRequests: number;
    requestId?: string;
  };
  initialSystemMessages?: unknown[];
  /** Latest plan-limit status Claude Code reported for this turn. */
  rateLimit?: RateLimitInfo;
}

function configuredCommand(env: Record<string, string | undefined>): string {
  return envValue(env, "PI_CLAUDE_CODE_COMMAND") || "claude";
}

/**
 * Read an environment entry. Windows environment blocks are case-insensitive
 * (`Path`, not `PATH`), and copying `process.env` into a plain object loses
 * Node's case-insensitive proxy, so look the name up case-insensitively there.
 */
function envValue(env: Record<string, string | undefined>, name: string): string | undefined {
  const direct = env[name];
  if (direct !== undefined) return direct;
  if (process.platform !== "win32") return undefined;
  const key = Object.keys(env).find((candidate) => candidate.toLowerCase() === name.toLowerCase());
  return key === undefined ? undefined : env[key];
}

async function executable(path: string): Promise<boolean> {
  try {
    await access(path, process.platform === "win32" ? fsConstants.F_OK : fsConstants.X_OK);
    return true;
  } catch {
    return false;
  }
}

/** Candidate paths for a command name, in the order Windows would resolve them. */
function commandCandidates(command: string, env: Record<string, string | undefined>): string[] {
  if (isAbsolute(command) || command.includes("/") || command.includes("\\")) return [resolve(command)];

  const extensions =
    process.platform === "win32"
      ? (envValue(env, "PATHEXT") || ".COM;.EXE;.BAT;.CMD").split(";").flatMap((suffix) => [suffix, suffix.toLowerCase()])
      : [""];
  const candidates: string[] = [];
  for (const directory of (envValue(env, "PATH") || "").split(delimiter)) {
    if (!directory) continue;
    for (const suffix of extensions) {
      candidates.push(join(directory, process.platform === "win32" && extname(command) ? command : command + suffix));
    }
  }
  return candidates;
}

export async function resolveClaudeExecutable(
  env: Record<string, string | undefined> = process.env,
): Promise<string | undefined> {
  for (const candidate of commandCandidates(configuredCommand(env), env)) {
    if (await executable(candidate)) return candidate;
  }
  return undefined;
}

/**
 * PowerShell host for a configured `.ps1` command. Noninteractive and
 * deterministic: an explicit override wins, then PowerShell 7 (`pwsh`) because
 * its native argument forwarding preserves embedded quotes, then the Windows
 * PowerShell that ships with every supported Windows release.
 */
function resolvePowerShell(env: Record<string, string | undefined>): string {
  const configured = envValue(env, POWERSHELL_ENV)?.trim();
  if (configured) return configured;
  for (const command of ["pwsh", "powershell"]) {
    const candidate = commandCandidates(command, env).find((path) => existsSync(path));
    if (candidate) return candidate;
  }
  return "powershell.exe";
}

function claudeEnvironment(env: Record<string, string | undefined>): Record<string, string> {
  const output: Record<string, string> = {};
  for (const [key, value] of Object.entries(env)) {
    if (value === undefined) continue;
    // Windows environment names are case-insensitive, so strip every spelling.
    const apiKey = process.platform === "win32" ? key.toUpperCase() === "ANTHROPIC_API_KEY" : key === "ANTHROPIC_API_KEY";
    if (!apiKey) output[key] = value;
  }
  const configDir = envValue(output, "PI_CLAUDE_CODE_CONFIG_DIR");
  if (configDir) output.CLAUDE_CONFIG_DIR = configDir;
  return output;
}

/** Run a Claude Code command to completion and capture its output. Exported for tests. */
export async function captureProcess(
  command: string,
  args: string[],
  env: Record<string, string>,
  signal?: AbortSignal,
  timeoutMs = 20_000,
): Promise<{ code: number; stdout: string; stderr: string }> {
  signal?.throwIfAborted();
  const child = spawnCommand(command, args, { env, stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "";
  let stderr = "";
  child.stdout?.setEncoding("utf8");
  child.stderr?.setEncoding("utf8");
  child.stdout?.on("data", (chunk: string) => (stdout = (stdout + chunk).slice(-1_000_000)));
  child.stderr?.on("data", (chunk: string) => (stderr = (stderr + chunk).slice(-65_536)));

  const abort = () => killProcessTree(child);
  signal?.addEventListener("abort", abort, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    abort();
  }, timeoutMs);
  try {
    const code = await childExit(child).catch((error: unknown) => {
      signal?.throwIfAborted();
      if (timedOut) throw new Error(`timed out after ${timeoutMs}ms`);
      throw error;
    });
    signal?.throwIfAborted();
    if (timedOut) throw new Error(`timed out after ${timeoutMs}ms`);
    return { code, stdout, stderr };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

function outputTail(text: string, limit = 500): string {
  const trimmed = text.trim();
  return trimmed.length > limit ? `...${trimmed.slice(-limit)}` : trimmed;
}

/** Parse the `claude auth status` payload, tolerating leading non-JSON noise. */
function statusPayload(stdout: string): Record<string, unknown> | undefined {
  const text = stdout.trim();
  if (!text) return undefined;
  const candidates = [text];
  const brace = text.indexOf("{");
  if (brace > 0) candidates.push(text.slice(brace));
  for (const candidate of candidates) {
    try {
      const parsed: unknown = JSON.parse(candidate);
      if (parsed && typeof parsed === "object") return parsed as Record<string, unknown>;
    } catch {
      // Try the next candidate; a parse failure is reported by the caller.
    }
  }
  return undefined;
}

export async function getClaudeStatus(
  envInput: Record<string, string | undefined> = process.env,
  signal?: AbortSignal,
  timeoutMs = 20_000,
): Promise<ClaudeStatus> {
  const env = claudeEnvironment(envInput);
  const command = await resolveClaudeExecutable(env);
  if (!command) return { available: false, loggedIn: false, subscription: false, detail: INSTALL_HINT };

  let result: { code: number; stdout: string; stderr: string };
  try {
    result = await captureProcess(command, ["auth", "status"], env, signal, timeoutMs);
  } catch (error) {
    if (signal?.aborted) throw error;
    const message = error instanceof Error ? error.message : String(error);
    return {
      available: true,
      loggedIn: false,
      subscription: false,
      command,
      diagnostic: true,
      detail: `Claude Code status check failed: ${message}`,
    };
  }

  const payload = statusPayload(result.stdout);
  if (!payload) {
    // A launch or CLI failure must not masquerade as a logged-out account.
    const output = outputTail(result.stdout) || outputTail(result.stderr) || "(no output)";
    return {
      available: true,
      loggedIn: false,
      subscription: false,
      command,
      diagnostic: true,
      detail: `Claude Code status check failed (exit ${result.code}): unexpected auth status output: ${output}`,
    };
  }

  if (typeof payload.loggedIn !== "boolean") {
    // The JSON may contain account details, so do not echo it in the diagnostic.
    return {
      available: true,
      loggedIn: false,
      subscription: false,
      command,
      diagnostic: true,
      detail: `Claude Code status check failed (exit ${result.code}): unexpected auth status output (no boolean loggedIn field)`,
    };
  }

  // Claude Code reports a logout as JSON with `loggedIn: false`, sometimes with
  // a non-zero exit code. Only a boolean loggedIn field is authoritative for login state.
  const loggedIn = payload.loggedIn === true;
  const plan = typeof payload.subscriptionType === "string" ? payload.subscriptionType : undefined;
  return {
    available: true,
    loggedIn,
    subscription: loggedIn && !!plan,
    command,
    authMethod: typeof payload.authMethod === "string" ? payload.authMethod : undefined,
    plan,
    detail: loggedIn ? undefined : LOGIN_HINT,
  };
}

const READY_STATUS_TTL_MS = 60_000;
/**
 * Identifies the Claude Code installation and account a status check applies to:
 * everything that changes which executable runs or which login it reads.
 */
export function claudeStatusKey(envInput: Record<string, string | undefined>): string {
  const env = claudeEnvironment(envInput);
  return JSON.stringify([
    configuredCommand(env),
    envValue(env, "PATH"),
    envValue(env, "HOME") ?? envValue(env, "USERPROFILE"),
    env.CLAUDE_CONFIG_DIR,
    envValue(env, POWERSHELL_ENV),
  ]);
}

const readyStatusCache = new Map<string, { command: string; expires: number }>();

/**
 * Resolve a logged-in Claude Code executable. Successful checks are cached
 * briefly because a fresh worker is spawned after every tool call, and an
 * extra `claude auth status` process on each of those turns adds latency.
 */
async function readyClaudeCommand(
  envInput: Record<string, string | undefined>,
  signal?: AbortSignal,
): Promise<string> {
  const env = claudeEnvironment(envInput);
  const key = claudeStatusKey(env);
  const cached = readyStatusCache.get(key);
  if (cached && cached.expires > Date.now()) return cached.command;

  const status = await getClaudeStatus(env, signal);
  if (!status.available || !status.command) throw new Error(INSTALL_HINT);
  if (!status.loggedIn) {
    readyStatusCache.delete(key);
    throw new Error(status.detail ?? LOGIN_HINT);
  }
  readyStatusCache.set(key, { command: status.command, expires: Date.now() + READY_STATUS_TTL_MS });
  return status.command;
}

function isDiscoveredModel(value: unknown): value is DiscoveredClaudeModel {
  if (!value || typeof value !== "object") return false;
  const model = value as Partial<DiscoveredClaudeModel>;
  return (
    typeof model.value === "string" &&
    typeof model.displayName === "string" &&
    typeof model.description === "string" &&
    (model.resolvedModel === undefined || typeof model.resolvedModel === "string")
  );
}

/** Ask the installed Claude Code process for the account's selectable model catalog. */
export async function discoverClaudeModels(
  envInput: Record<string, string | undefined> = process.env,
  signal?: AbortSignal,
  timeoutMs = 20_000,
): Promise<DiscoveredClaudeModel[]> {
  signal?.throwIfAborted();
  const env = processEnvironment(envInput, {}, "discovery");
  const command = await resolveClaudeExecutable(env);
  if (!command) throw new Error(INSTALL_HINT);

  const args = [
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--model",
    "default",
    "--tools",
    "",
    "--setting-sources",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--permission-mode",
    "dontAsk",
    "--permission-prompts",
    "none",
    "--no-session-persistence",
    "--mcp-config",
    JSON.stringify({ mcpServers: {} }),
  ];
  const child = spawnCommand(command, args, {
    cwd: process.cwd(),
    env,
    detached: process.platform !== "win32",
    windowsHide: true,
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stderr = "";
  child.stderr?.setEncoding("utf8");
  child.stderr?.on("data", (chunk: string) => (stderr = (stderr + chunk).slice(-65_536)));

  const abort = () => killProcessTree(child);
  signal?.addEventListener("abort", abort, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    killProcessTree(child);
  }, timeoutMs);

  const requestId = `pi-models-${Date.now()}`;
  child.stdin?.write(
    `${JSON.stringify({ type: "control_request", request_id: requestId, request: { subtype: "initialize" } })}\n`,
  );
  child.stdin?.end(
    `${JSON.stringify({
      type: "user",
      message: { role: "user", content: [{ type: "text", text: "model-catalog-probe" }] },
      shouldQuery: false,
    })}\n`,
  );

  let models: DiscoveredClaudeModel[] | undefined;
  try {
    const reader = createInterface({ input: child.stdout!, crlfDelay: Infinity });
    for await (const line of reader) {
      if (!line.trim()) continue;
      let event: Record<string, unknown>;
      try {
        event = JSON.parse(line) as Record<string, unknown>;
      } catch {
        continue;
      }
      if (event.type !== "control_response") continue;
      const envelope = event.response as Record<string, unknown> | undefined;
      if (envelope?.request_id !== requestId || envelope.subtype !== "success") continue;
      const response = envelope.response as Record<string, unknown> | undefined;
      if (Array.isArray(response?.models)) models = response.models.filter(isDiscoveredModel);
    }
    const exitCode = await childExit(child);
    signal?.throwIfAborted();
    if (timedOut) throw new Error("Claude Code model discovery timed out");
    if (exitCode !== 0) throw new Error(`Claude Code model discovery failed${stderr ? `: ${stderr.trim().slice(-500)}` : ""}`);
    if (!models?.length) throw new Error("Claude Code returned no selectable models");
    return models;
  } catch (error) {
    if (timedOut) throw new Error("Claude Code model discovery timed out", { cause: error });
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
    if (child.exitCode === null) killProcessTree(child);
  }
}

// cmd.exe reparses the whole `/c` string, so tokens need cmd-level escaping in
// addition to the quoting the receiving program's own command line parser
// (CommandLineToArgvW) expects. The token rules below follow https://qntm.org/cmd.
const CMD_META_CHARS = /([()\][%!^"`<>&|;, *?])/gu;

function escapeCmdCommand(value: string): string {
  return value.replace(CMD_META_CHARS, "^$1");
}

function escapeCmdArgument(value: string): string {
  // Double backslashes that precede a quote, or that would precede the closing
  // quote added below, so the child's parser restores them verbatim.
  const quoted = `"${value.replace(/(?=(\\+?)?)\1"/gu, '$1$1\\"').replace(/(?=(\\+?)?)\1$/u, "$1$1")}"`;
  return quoted.replace(CMD_META_CHARS, "^$1");
}

/** PowerShell single-quoted literal: everything is literal except `'`, which doubles. */
function powershellLiteral(value: string): string {
  return `'${value.replace(/'/gu, "''")}'`;
}

interface CommandInvocation {
  command: string;
  args: string[];
  windowsVerbatimArguments?: true;
}

/** Resolve vendor-configured Windows shims without delegating quoting to a shell. */
function commandInvocation(command: string, args: string[], env: NodeJS.ProcessEnv): CommandInvocation {
  if (process.platform !== "win32") return { command, args };
  if (/\.(?:cmd|bat)$/iu.test(command)) {
    const comspec = envValue(env, "COMSPEC") || process.env.COMSPEC || "cmd.exe";
    const line = `"${[escapeCmdCommand(command), ...args.map(escapeCmdArgument)].join(" ")}"`;
    return { command: comspec, args: ["/d", "/s", "/c", line], windowsVerbatimArguments: true };
  }
  if (!/\.ps1$/iu.test(command)) return { command, args };

  // -EncodedCommand avoids Windows argument reparsing; preserve the script exit code.
  const script = [
    [`& ${powershellLiteral(command)}`, ...args.map(powershellLiteral)].join(" "),
    "$ok = $?",
    "if ($LASTEXITCODE) { exit $LASTEXITCODE }",
    "if (-not $ok) { exit 1 }",
  ].join("; ");
  const encoded = Buffer.from(script, "utf16le").toString("base64");
  return {
    command: resolvePowerShell(env),
    args: ["-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
  };
}

/** Status and discovery still own their native capture and launch. */
export function spawnCommand(command: string, args: string[], options: Parameters<typeof spawn>[2]): ChildProcess {
  const invocation = commandInvocation(command, args, options?.env ?? process.env);
  return spawn(invocation.command, invocation.args, {
    ...options,
    ...(invocation.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
  });
}

function childExit(child: ChildProcess): Promise<number> {
  return new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("exit", (code, signal) => {
      if (code !== null) resolve(code);
      else reject(new Error(`Claude Code exited from signal ${signal ?? "unknown"}`));
    });
  });
}

export function killProcessTree(child: ChildProcess, signal: NodeJS.Signals = "SIGKILL"): void {
  if (child.exitCode !== null || child.signalCode !== null || child.pid === undefined) return;
  if (process.platform === "win32") {
    const killer = spawn("taskkill", ["/F", "/T", "/PID", String(child.pid)], {
      stdio: "ignore",
      windowsHide: true,
    });
    killer.unref();
    return;
  }
  try {
    process.kill(-child.pid, signal);
  } catch {
    try {
      child.kill(signal);
    } catch {
      // It exited between the checks.
    }
  }
}

// Claude Code flushes its OTEL logs/metrics on SIGTERM (about 1-2 s); SIGKILL
// drops everything buffered since the last export interval. The shared runtime
// spends one cooperative budget on the EOF wait and another on the SIGTERM wait,
// so the budget is sized for the flush rather than for a total shutdown time.
const CLAUDE_COOPERATIVE_GRACE_MS = 2_000;

/** Resolve with a promise's value, or `undefined` when it does not settle in time. */
function within<T>(promise: Promise<T>, ms: number): Promise<T | undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), ms);
    timer.unref?.();
    const settle = (value: T | undefined) => {
      clearTimeout(timer);
      resolve(value);
    };
    promise.then(settle, () => settle(undefined));
  });
}

class AsyncQueue<T> {
  private readonly values: T[] = [];
  private readonly waiters: Array<(value: IteratorResult<T>) => void> = [];
  private ended = false;
  private failure?: Error;

  push(value: T): void {
    const waiter = this.waiters.shift();
    if (waiter) waiter({ value, done: false });
    else this.values.push(value);
  }

  end(error?: Error): void {
    this.ended = true;
    this.failure = error;
    for (const waiter of this.waiters.splice(0)) waiter({ value: undefined, done: true });
  }

  async next(signal: AbortSignal | undefined, timeoutMs: number): Promise<T | undefined> {
    if (this.values.length) return this.values.shift();
    if (this.ended) {
      if (this.failure) throw this.failure;
      return undefined;
    }
    signal?.throwIfAborted();

    return new Promise<T | undefined>((resolve, reject) => {
      let settled = false;
      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
        const index = this.waiters.indexOf(waiter);
        if (index >= 0) this.waiters.splice(index, 1);
        fn();
      };
      const waiter = (item: IteratorResult<T>) =>
        finish(() => {
          if (item.done && this.failure) reject(this.failure);
          else resolve(item.done ? undefined : item.value);
        });
      const onAbort = () => finish(() => reject(signal?.reason ?? new Error("Claude Code request aborted")));
      const timer = setTimeout(() => finish(() => reject(new Error("Claude Code stream timed out"))), timeoutMs);
      this.waiters.push(waiter);
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
}

function conflictingEnvironment(env: Record<string, string>): string[] {
  const conflicts = ["ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_FOUNDRY_API_KEY"].filter(
    (key) => !!env[key],
  );
  for (const key of ["CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"]) {
    if (envFlagEnabled(env[key])) conflicts.push(key);
  }
  return conflicts;
}

/**
 * Upstream the turn relay forwards to: an explicit input wins, then
 * PI_CLAUDE_CODE_UPSTREAM_URL (for a local gateway such as a
 * context-compression proxy), then Anthropic. TurnRelay still accepts only
 * HTTPS or loopback HTTP.
 */
function upstreamUrlFor(input: RunClaudeInput, env: Record<string, string>): string {
  return input.upstreamUrl ?? envValue(env, "PI_CLAUDE_CODE_UPSTREAM_URL") ?? "https://api.anthropic.com";
}

/**
 * Environment markers Claude Code sets on its own child processes. When Pi
 * itself was started from inside a Claude Code session, they describe that
 * outer session, not the worker we are launching.
 */
const PARENT_CLAUDE_SESSION_ENV = new Set([
  "CLAUDECODE",
  "CLAUDE_CODE_CHILD_SESSION",
  "CLAUDE_CODE_SESSION_ID",
  "CLAUDE_CODE_SESSION_ATTENDED",
  "CLAUDE_PID",
  "CLAUDE_EFFORT",
  "TRACEPARENT",
  "CLAUDE_CODE_INVOKED_SKILLS",
  "CLAUDE_ENV_FILE",
  "CLAUDE_CODE_ENTRYPOINT",
  "CLAUDE_AGENT_SDK_VERSION",
  "CLAUDE_CODE_EXECPATH",
  "CLAUDE_CODE_SSE_PORT",
  "CLAUDE_CODE_MESSAGING_SOCKET",
  "CLAUDE_CODE_MESSAGING_TOKEN",
]);

function inheritedEnvironment(): Record<string, string | undefined> {
  const parent = { ...process.env };
  if (!envValue(parent, "CLAUDECODE")) return parent;
  for (const key of Object.keys(parent)) {
    const marker = process.platform === "win32" ? key.toUpperCase() : key;
    if (PARENT_CLAUDE_SESSION_ENV.has(marker)) delete parent[key];
  }
  return parent;
}

function processEnvironment(
  input: Record<string, string | undefined> | undefined,
  extraBody: Record<string, unknown>,
  purpose: "request" | "discovery" = "request",
): Record<string, string> {
  const env = claudeEnvironment({ ...inheritedEnvironment(), ...input });
  const conflicts = conflictingEnvironment(env);
  if (conflicts.length) {
    throw new Error(`Claude Code subscription provider refuses conflicting auth/backend overrides: ${conflicts.join(", ")}`);
  }
  delete env.CLAUDE_CODE_EXTRA_BODY;
  Object.assign(env, {
    CLAUDE_CODE_ENTRYPOINT: "pi-agent",
    ENABLE_CLAUDEAI_MCP_SERVERS: "0",
    ENABLE_TOOL_SEARCH: "false",
    CLAUDE_CODE_ELEGANT_MEADOW: "0",
    CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH: "16384",
    DISABLE_AUTOUPDATER: "1",
    DISABLE_FEEDBACK_COMMAND: "1",
    CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL: "1",
    CLAUDE_CODE_DISABLE_FILE_MENTIONS: "1",
    CLAUDE_CODE_DISABLE_ATTACHMENTS: "1",
    // Claude Code would add these as reminders to user messages and tool
    // results. The relay also strips anything else it adds there.
    CLAUDE_CODE_DISABLE_AUTO_MEMORY: "1",
    CLAUDE_CODE_DISABLE_CLAUDE_MDS: "1",
    CLAUDE_CODE_MAX_RETRIES: "0",
    DISABLE_AUTO_COMPACT: "1",
    DISABLE_COMPACT: "1",
    CLAUDE_CODE_TOTAL_TOKENS_REMINDER: "off",
    CLAUDE_CODE_SILENT_TURN_REMINDER: "off",
    DISABLE_ERROR_REPORTING: "1",
  });
  // These flags also disable the feature flags that unlock Claude Code's served
  // model catalog. Discovery inherits the user's choices instead of forcing them;
  // conversation workers remain isolated from nonessential traffic.
  if (purpose === "request") {
    env.CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1";
    env.DISABLE_TELEMETRY = "1";
  }
  if (typeof extraBody.max_tokens === "number") env.CLAUDE_CODE_MAX_OUTPUT_TOKENS = String(extraBody.max_tokens);
  return env;
}

/** True when the result names user messages and this turn's frame is not one of them. */
function resultIsForAnotherMessage(result: NativeResult, uuid: string): boolean {
  const ids = result.user_message_uuids;
  return Array.isArray(ids) && ids.length > 0 && !ids.includes(uuid);
}

function nativeErrorText(event: Extract<NativeOutputEvent, { type: "assistant" }>): string | undefined {
  const messageError = (event.message as Record<string, unknown>).error;
  if (!event.error && !messageError) return undefined;
  return event.message.content
    .filter((block): block is Extract<(typeof event.message.content)[number], { type: "text" }> => block.type === "text")
    .map((block) => block.text)
    .join("\n");
}

function withoutCacheControl(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(withoutCacheControl);
  if (!value || typeof value !== "object") return value;
  const output: Record<string, unknown> = {};
  for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
    if (key !== "cache_control") output[key] = withoutCacheControl(child);
  }
  return output;
}

interface NativeRequestMessage {
  role?: string;
  content?: unknown;
  output_config?: unknown;
}

function requestMessages(body: Buffer | undefined): NativeRequestMessage[] | undefined {
  if (!body) return undefined;
  try {
    const payload = JSON.parse(body.toString("utf8")) as { messages?: unknown };
    return Array.isArray(payload.messages) ? (payload.messages as NativeRequestMessage[]) : undefined;
  } catch {
    return undefined;
  }
}

function deriveInitialSystemMessages(body: Buffer | undefined): unknown[] | undefined {
  const messages = requestMessages(body);
  if (messages?.[0]?.role !== "user") return undefined;
  let end = 1;
  while (messages[end]?.role === "system") end += 1;
  const systems = messages.slice(1, end);

  // A replayed history from an older carrier has the date reminder at the
  // moving tail rather than in the initial environment reminder. Snapshot it
  // beside the environment so the next request has a stable prefix.
  let trailingStart = messages.length;
  while (trailingStart > end && messages[trailingStart - 1]?.role === "system") trailingStart -= 1;
  if (trailingStart < messages.length) systems.push(...messages.slice(trailingStart));
  return systems.length ? structuredClone(systems) : undefined;
}

function contentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) =>
      block && typeof block === "object" && typeof (block as Record<string, unknown>).text === "string"
        ? ((block as Record<string, unknown>).text as string)
        : "",
    )
    .join("");
}

function setCacheBreakpoint(message: NativeRequestMessage): void {
  if (typeof message.content === "string") {
    message.content = [
      { type: "text", text: message.content, cache_control: { type: "ephemeral", ttl: "1h" } },
    ];
    return;
  }
  if (!Array.isArray(message.content) || message.content.length === 0) return;
  const last = message.content.at(-1);
  if (!last || typeof last !== "object") return;
  // One breakpoint per message: Claude Code may already have marked an earlier
  // block (e.g. a trailing date-reminder system message), and a second marker
  // here would exceed Anthropic's four-breakpoint limit.
  for (const block of message.content) {
    if (block && typeof block === "object") delete (block as Record<string, unknown>).cache_control;
  }
  (last as Record<string, unknown>).cache_control = { type: "ephemeral", ttl: "1h" };
}

function setReplayCacheBreakpoints(messages: NativeRequestMessage[]): void {
  // This function owns the conversation breakpoints. Claude Code marks its newest
  // user message; when a system message follows it (Pi's mid-session prompt update,
  // a tool change), keeping that marker next to the final and previous-query ones
  // made five markers and a 400 ("A maximum of 4 blocks with cache_control").
  // The same goes for Claude Code's own marked system tail (date reminder) once Pi's
  // system history follows it. Only the environment message (index 1) keeps its marker.
  messages.forEach((message, index) => {
    const environment = message.role === "system" && index === 1 && index < messages.length - 1;
    if (environment || !Array.isArray(message.content)) return;
    // Block level only: a cache_control key inside a tool call's input is the model's own data.
    for (const block of message.content) {
      if (block && typeof block === "object") delete (block as Record<string, unknown>).cache_control;
    }
  });
  const userIndexes = messages
    .map((message, index) => (message.role === "user" ? index : -1))
    .filter((index) => index >= 0);
  if (userIndexes.length >= 3) {
    // Claude permits four cache breakpoints. Its two system-prompt markers
    // consume half of them, so once a prior queried user exists, move the
    // native environment marker to that exact previous query boundary. This
    // avoids relying on automatic lookback (notably unreliable with images).
    for (const message of messages) {
      if (message.role === "system") message.content = withoutCacheControl(message.content);
    }
    setCacheBreakpoint(messages[userIndexes.at(-2)!]!);
  }

  // The final breakpoint goes on the newest non-system message. A date reminder
  // after it moves to the new end on the next turn, so a breakpoint on it would
  // cache a prefix that the next turn cannot read.
  const finalIndex = messages.findLastIndex((message) => message.role !== "system");
  for (const message of messages.slice(finalIndex + 1)) {
    message.content = withoutCacheControl(message.content);
  }

  if (finalIndex >= 0) {
    setCacheBreakpoint(messages[finalIndex]!);
  }
}

type ContentBlock = Record<string, unknown>;

function isBlock(value: unknown): value is ContentBlock {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

/** Claude Code's note after an image it downscaled, mapping coordinates to the original. */
function isImageScaleNote(block: unknown): block is ContentBlock & { text: string } {
  return (
    isBlock(block) &&
    block.type === "text" &&
    typeof block.text === "string" &&
    /^\[Image: original \d+x\d+/u.test(block.text)
  );
}

function isMediaRemovedNote(block: unknown): block is ContentBlock & { text: string } {
  return isBlock(block) && block.type === "text" && typeof block.text === "string" &&
    block.text.startsWith("[media removed: request limit.");
}

function isImageBlock(block: unknown): block is ContentBlock {
  return isBlock(block) && block.type === "image";
}

function imageBytes(block: ContentBlock): string | undefined {
  const source = block.source;
  return isBlock(source) && typeof source.data === "string" ? source.data : undefined;
}

/**
 * Rebuild native user content from Pi's canonical blocks. Claude Code adds
 * reminders (auto-memory, account context, attachments) to user messages and
 * appends them to tool-result text; none of that is Pi history. Canonical
 * blocks are matched in order to Claude Code's blocks by type, and anything
 * Claude Code added is dropped. Images are the exception: Claude Code may
 * downscale them and add a coordinate note, so its copies are kept. It can
 * also prune the oldest images to fit its media limit; those stay removed
 * (sending them back would only hit the same limit), along with the note
 * Claude Code leaves in their place.
 */
function alignCanonicalContent(canonical: unknown[], wire: unknown[], where: string): unknown[] {
  const output: unknown[] = [];
  let cursor = 0;
  const canonicalImages = canonical.filter(isImageBlock);
  const wireImages = wire.filter(isImageBlock);
  const missingImages = canonicalImages.length - wireImages.length;
  if (missingImages > 0) {
    // Claude Code prunes the oldest first. When bytes survived unchanged, use
    // them to reject a contradictory order rather than moving the image earlier/later.
    const retained = new Set(canonicalImages.slice(missingImages).map(imageBytes));
    const pruned = new Set(canonicalImages.slice(0, missingImages).map(imageBytes));
    if (wireImages.some((block) => {
      const bytes = imageBytes(block);
      return bytes !== undefined && pruned.has(bytes) && !retained.has(bytes);
    })) throw new Error(`Claude Code request lost images outside the oldest-first order in ${where}`);
  }
  let remainingPruned = missingImages;
  for (const [position, block] of canonical.entries()) {
    if (!isBlock(block)) throw new Error(`Claude Code request has an invalid canonical block in ${where}`);
    if (block.type === "image" && remainingPruned > 0) {
      remainingPruned--;
      const note = wire[cursor];
      const next = canonical[position + 1];
      // Do not search ahead for a note: it may belong to a later block, on
      // the other side of a Pi text block or another tool result.
      if (isMediaRemovedNote(note) && !(isBlock(next) && next.type === "text" && next.text === note.text)) {
        output.push(withoutCacheControl(note));
        cursor++;
      }
      continue;
    }
    const index = wire.findIndex(
      (candidate, position) =>
        position >= cursor &&
        isBlock(candidate) &&
        candidate.type === block.type &&
        (missingImages <= 0 || !isMediaRemovedNote(candidate) || candidate.text === block.text) &&
        (block.type !== "tool_result" || candidate.tool_use_id === block.tool_use_id),
    );
    if (index < 0) throw new Error(`Claude Code request lost a ${String(block.type)} block in ${where}`);
    const native = wire[index] as ContentBlock;
    cursor = index + 1;

    if (block.type === "image") {
      output.push(withoutCacheControl(native));
      const next = canonical[position + 1];
      const note = wire[cursor];
      // An identical note belongs to Pi's next block, not to the image.
      if (isImageScaleNote(note) && !(isBlock(next) && next.type === "text" && next.text === note.text)) {
        output.push(withoutCacheControl(wire[cursor++]));
      }
    } else if (block.type === "tool_result" && Array.isArray(block.content) && Array.isArray(native.content)) {
      output.push({ ...structuredClone(block), content: alignCanonicalContent(block.content, native.content, where) });
    } else {
      output.push(structuredClone(block));
    }
  }
  // An image-only user message can lose every block. Keep its replay
  // boundary without sending an empty content array or restoring the media.
  return !output.length && missingImages > 0
    ? [{ type: "text", text: "[Image removed to fit the request's media limit.]" }]
    : output;
}

/** Replace every native user message's content with Pi's canonical content for it. */
function restoreCanonicalUserContent(messages: NativeRequestMessage[], frames: NativeFrame[]): void {
  const canonical = frames.filter((frame) => frame.type === "user");
  const native = messages.filter((message) => message.role === "user");
  if (native.length !== canonical.length) {
    throw new Error(
      `Claude Code request has ${native.length} user messages where Pi's history has ${canonical.length}. ` +
        "Check `claude --version` and update Claude Code if it is out of date.",
    );
  }
  native.forEach((message, index) => {
    const wire = Array.isArray(message.content)
      ? message.content
      : typeof message.content === "string"
        ? [{ type: "text", text: message.content }]
        : [];
    // Keep Claude Code's breakpoint on this message even if it marked a dropped block.
    const marker = (wire.findLast((block) => isBlock(block) && block.cache_control) as ContentBlock | undefined)
      ?.cache_control;
    const content = alignCanonicalContent(canonical[index]!.message.content, wire, `user message ${index}`);
    if (marker && content.length) {
      content[content.length - 1] = { ...(content.at(-1) as ContentBlock), cache_control: structuredClone(marker) };
    }
    message.content = content;
  });
}

const DATE_REMINDER = /^Today's date is \d{4}-\d{2}-\d{2}\.$/u;

/** Normalize native-only date blocks before adding Pi's own system history. */
function takeDateReminder(messages: NativeRequestMessage[]): string | undefined {
  let end = 1;
  while (messages[end]?.role === "system") end++;
  const leading = messages.slice(1, end).map((message) => contentText(message.content)).join("\n");
  let newest: string | undefined;
  for (let index = end; index < messages.length; index++) {
    const message = messages[index]!;
    if (message.role !== "system") continue;
    const blocks = typeof message.content === "string" ? [{ type: "text", text: message.content }] : message.content;
    if (!Array.isArray(blocks)) continue;
    const remaining = blocks.filter((block) => {
      if (!isBlock(block) || block.type !== "text" || typeof block.text !== "string") return true;
      const date = block.text.trim();
      if (!DATE_REMINDER.test(date)) return true;
      newest = date;
      return false;
    });
    if (remaining.length === blocks.length) continue;
    if (remaining.length) message.content = remaining;
    else messages.splice(index--, 1);
  }
  return newest && !leading.includes(newest) ? newest : undefined;
}

function injectNativeSystemMessages(
  messages: NativeRequestMessage[],
  injections: NativeSystemInjection[],
): NativeRequestMessage[] {
  const byAssistant = new Map<number, NativeRequestMessage[]>();
  const trailing: NativeRequestMessage[] = [];
  for (const injection of injections) {
    const message = { role: "system", content: structuredClone(injection.content) };
    if (injection.beforeAssistant === null) trailing.push(message);
    else {
      const pending = byAssistant.get(injection.beforeAssistant) ?? [];
      pending.push(message);
      byAssistant.set(injection.beforeAssistant, pending);
    }
  }

  const output: NativeRequestMessage[] = [];
  let assistantOrdinal = 0;
  for (const message of messages) {
    if (message.role === "assistant") {
      output.push(...(byAssistant.get(assistantOrdinal) ?? []));
      byAssistant.delete(assistantOrdinal);
      assistantOrdinal += 1;
    }
    output.push(message);
  }
  if (byAssistant.size > 0) throw new Error("Claude Code request lost an assistant boundary needed by system history");
  output.push(...trailing);
  return output;
}

function normalizeLeadingSystemCache(system: unknown): void {
  if (!Array.isArray(system)) return;
  for (const block of system) {
    if (block && typeof block === "object") delete (block as Record<string, unknown>).cache_control;
  }
  const last = system.at(-1);
  if (last && typeof last === "object") {
    (last as Record<string, unknown>).cache_control = { type: "ephemeral", ttl: "1h" };
  }
}

const MAX_CACHE_BREAKPOINTS = 4;

/**
 * Trim to Anthropic's four-breakpoint limit, dropping the markers that cache
 * the least.
 *
 * A breakpoint caches the prefix up to it, so the markers worth keeping bound
 * the largest stable regions: the tool schemas, the newest system block, and
 * the two most recent message boundaries. Claude Code marks its own system
 * blocks, so a request can arrive one over the limit; trimming from the front
 * spent the tool-schema marker first, and its miss invalidates every later
 * prefix as well.
 *
 * Counts only API cache markers, not fields with the same name inside tool
 * schemas or arguments.
 */
function capCacheBreakpoints(tools: unknown, system: unknown, messages: NativeRequestMessage[]): void {
  const marked = (blocks: unknown): ContentBlock[] =>
    Array.isArray(blocks)
      ? blocks.filter(isBlock).filter((block) => Object.hasOwn(block, "cache_control"))
      : [];
  const toolMarkers = marked(tools);
  const systemMarkers = marked(system);
  const messageMarkers = messages.flatMap((message) => marked(message.content));
  const excess = toolMarkers.length + systemMarkers.length + messageMarkers.length - MAX_CACHE_BREAKPOINTS;
  if (excess <= 0) return;
  // Lowest value first: old message boundaries, then Claude Code's extra system
  // blocks, then the tool schemas.
  const victims = [
    ...messageMarkers.slice(0, Math.max(0, messageMarkers.length - 2)),
    ...systemMarkers.slice(0, Math.max(0, systemMarkers.length - 1)),
    ...toolMarkers.slice(0, Math.max(0, toolMarkers.length - 1)),
  ];
  for (const block of victims.slice(0, excess)) delete block.cache_control;
}

/** Index after the system messages that follow the first user message. */
function leadingSystemEnd(messages: NativeRequestMessage[]): number {
  let end = 1;
  while (messages[end]?.role === "system") end += 1;

  return end;
}

/** The text of the system messages that follow the first user message. */
function leadingSystemText(messages: NativeRequestMessage[]): string {
  return messages
    .slice(1, leadingSystemEnd(messages))
    .map((message) => contentText(message.content))
    .join("\n");
}

/**
 * Drop later system messages that only repeat the leading ones. Claude Code
 * appends a date reminder after the newest message when it replays a history,
 * but a warm process does not have it at that position. Kept anywhere past the
 * leading block, the copy changes the request prefix between turns and the
 * prompt cache misses. The leading environment message already carries it.
 */
function withoutRepeatedSystemMessages(messages: NativeRequestMessage[]): NativeRequestMessage[] {
  const leadingEnd = leadingSystemEnd(messages);
  const leadingText = leadingSystemText(messages);

  return messages.filter((message, index) => {
    if (index < leadingEnd || message.role !== "system") {
      return true;
    }

    const text = contentText(message.content);

    return !text || !leadingText.includes(text);
  });
}

export function rewriteInitialRequest(
  body: Buffer,
  frames: NativeFrame[],
  initialSystemMessages: unknown[] | undefined,
  nativeSystemInjections?: NativeSystemInjection[],
): Buffer {
  const payload = JSON.parse(body.toString("utf8")) as {
    messages?: NativeRequestMessage[];
    system?: unknown;
    tools?: unknown;
  };
  let messages = payload.messages;
  const first = messages?.[0];
  // Claude Code sends a plain string when the prompt looks like a slash command ("/tmp/x.jpg ...").
  if (first?.role === "user" && typeof first.content === "string") {
    first.content = [{ type: "text", text: first.content }];
  }
  if (!Array.isArray(messages) || first?.role !== "user" || !Array.isArray(first.content)) {
    throw new Error("Claude Code request is missing its initial user message");
  }
  restoreCanonicalUserContent(messages, frames);

  // A first-turn capture is not a capability signal: Haiku 4.5 can emit a
  // system reminder initially but reject that role on a plain follow-up. Restoring
  // the capture is therefore conditional on the forwarded request carrying the role
  // anyway: native injections introduce it, and a body that arrived with a system
  // message keeps it, since a date reminder found here is re-appended below.
  const restoreSystems = Boolean(initialSystemMessages?.length) &&
    (nativeSystemInjections !== undefined || messages.some((message) => message.role === "system"));
  if (restoreSystems && initialSystemMessages) {
    let systemEnd = 1;
    while (messages[systemEnd]?.role === "system") systemEnd += 1;
    const restored = structuredClone(initialSystemMessages) as NativeRequestMessage[];
    if (!nativeSystemInjections) for (const system of restored) delete system.output_config;
    messages.splice(1, systemEnd - 1, ...restored);

    const initialText = initialSystemMessages
      .map((message) => contentText((message as NativeRequestMessage).content))
      .join("\n");
    while (messages.at(-1)?.role === "system") {
      const trailingText = contentText(messages.at(-1)?.content);
      if (!trailingText || !initialText.includes(trailingText)) break;
      messages.pop();
    }
  }

  messages = withoutRepeatedSystemMessages(messages);
  payload.messages = messages;

  const date = takeDateReminder(messages);
  if (nativeSystemInjections) {
    messages = injectNativeSystemMessages(messages, nativeSystemInjections);
    payload.messages = messages;
    normalizeLeadingSystemCache(payload.system);
  }
  if (restoreSystems || nativeSystemInjections) setReplayCacheBreakpoints(messages);
  // A new date belongs after the cache prefix: it moves with the newest turn.
  if (date) messages.push({ role: "system", content: date });
  capCacheBreakpoints(payload.tools, payload.system, messages);

  return Buffer.from(JSON.stringify(payload));
}

/**
 * How long an idle warm Claude Code process is kept after its last successful
 * turn. The prompt-cache breakpoints use Anthropic's one-hour TTL, so a pause
 * inside that window should still reuse the process and its exact continuation
 * instead of paying a fresh spawn and full history replay.
 */
export const CLAUDE_PROCESS_IDLE_MS = 60 * 60 * 1_000;

/** Remaining idle lifetime for a warm process last used at `lastUsed`. */
export function claudeProcessRemainingLifetime(lastUsed: number, now = Date.now()): number {
  return Math.max(0, CLAUDE_PROCESS_IDLE_MS - (now - lastUsed));
}

const MAX_CACHED_CLAUDE_PROCESSES = 2;
const MAX_CLAUDE_FRAME_BYTES = 32 * 1024 * 1024;
// Long enough for a worker that closes stdout and then exits to report its own
// code, short enough that a wedged one cannot hold a failed turn.
const CLAUDE_EXIT_REPORT_MS = 2_000;
const TRANSIENT_STREAM_ERRORS = new Set(["api_error", "overloaded_error"]);

interface ClaudeLaunchPlan {
  env: Record<string, string>;
  fingerprint: string;
  timeoutMs: number;
}

function canonicalJson(value: unknown): string {
  if (value === undefined) return "null";
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  return `{${Object.entries(value as Record<string, unknown>)
    .filter(([, child]) => child !== undefined)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, child]) => `${JSON.stringify(key)}:${canonicalJson(child)}`)
    .join(",")}}`;
}

function digest(value: unknown): string {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}

function frameHistoryHash(frames: NativeFrame[]): string {
  return digest(
    frames.map((frame) => ({
      type: frame.type,
      // Allowlist: commit() builds its frame without the replay-only model tag; add new frame fields here too.
      message: { role: frame.message.role, content: frame.message.content },
    })),
  );
}

function launchPlan(input: RunClaudeInput): ClaudeLaunchPlan {
  const timeoutMs = input.timeoutMs ?? 180_000;
  const env = processEnvironment(input.env, input.extraBody);
  return {
    env,
    timeoutMs,
    fingerprint: digest({
      command: configuredCommand(env),
      cwd: resolve(input.cwd ?? process.cwd()),
      env,
      extraBody: input.extraBody,
      manifest: input.manifest,
      model: input.model,
      systemPrompt: input.systemPrompt,
      timeoutMs,
      upstreamUrl: upstreamUrlFor(input, env),
    }),
  };
}

class ClaudeProcess {
  busy = false;
  lastUsed = Date.now();

  private tipHash?: string;
  private expiryTimer?: NodeJS.Timeout;
  private closed = false;
  private closing?: Promise<void>;
  private delivered = false;

  readonly fingerprint: string;
  private readonly root: string;
  private readonly child: AgentProcess;
  private readonly relay: TurnRelay;
  private readonly queue: AsyncQueue<NativeOutputEvent>;
  private readonly readTask: Promise<void>;
  private readonly timeoutMs: number;

  private constructor(
    fingerprint: string,
    root: string,
    child: AgentProcess,
    relay: TurnRelay,
    queue: AsyncQueue<NativeOutputEvent>,
    readTask: Promise<void>,
    timeoutMs: number,
  ) {
    this.fingerprint = fingerprint;
    this.root = root;
    this.child = child;
    this.relay = relay;
    this.queue = queue;
    this.readTask = readTask;
    this.timeoutMs = timeoutMs;
  }

  static async create(input: RunClaudeInput, plan: ClaudeLaunchPlan): Promise<ClaudeProcess> {
    input.signal?.throwIfAborted();
    const command = await readyClaudeCommand({ ...process.env, ...input.env }, input.signal);

    const root = await mkdtemp(join(tmpdir(), "pi-claude-code-"));
    const toolsPath = join(root, "tools.json");
    const settingsPath = join(root, "settings.json");
    const systemPath = join(root, "system.md");
    const inertMcpPath = fileURLToPath(new URL("./inert-mcp.mjs", import.meta.url));
    let child: AgentProcess | undefined;
    let relay: TurnRelay | undefined;

    try {
      await Promise.all([
        writeFile(toolsPath, JSON.stringify(input.manifest), "utf8"),
        writeFile(settingsPath, JSON.stringify({ env: { CLAUDE_CODE_EXTRA_BODY: JSON.stringify(input.extraBody) } }), "utf8"),
        writeFile(systemPath, input.systemPrompt, "utf8"),
      ]);

      relay = new TurnRelay(upstreamUrlFor(input, plan.env), plan.timeoutMs);
      const env = { ...plan.env, ANTHROPIC_BASE_URL: await relay.start() };
      const mcp = {
        mcpServers: {
          // Standalone Pi is a Bun-compiled binary, so process.execPath is `pi`
          // itself rather than a JS runtime. BUN_BE_BUN makes it run the script
          // as Bun; Node ignores it.
          pi: { command: process.execPath, args: [inertMcpPath, toolsPath], env: { BUN_BE_BUN: "1" } },
        },
      };
      const args = [
        "-p",
        "--model",
        input.model,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--tools",
        "",
        "--system-prompt-file",
        systemPath,
        "--settings",
        settingsPath,
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--max-turns",
        "1",
        "--permission-mode",
        "dontAsk",
        "--no-session-persistence",
        "--mcp-config",
        JSON.stringify(mcp),
      ];

      input.signal?.throwIfAborted();
      const invocation = commandInvocation(command, args, env);
      child = startAgentProcess(invocation.command, invocation.args, {
        // Claude Code tells the model its process cwd. Keep transport files
        // private while exposing Pi's real working directory to the model.
        cwd: input.cwd ?? process.cwd(),
        env,
        signal: input.signal,
        stderrTailBytes: 65_536,
        windowsVerbatimArguments: invocation.windowsVerbatimArguments,
      });
      const queue = new AsyncQueue<NativeOutputEvent>();
      const reader = readFrames(child.stdout, { maxFrameBytes: MAX_CLAUDE_FRAME_BYTES });
      const readTask = (async () => {
        try {
          for await (const line of reader) {
            if (!line.trim()) continue;
            try {
              queue.push(JSON.parse(line) as NativeOutputEvent);
            } catch (error) {
              throw new Error(`Invalid Claude Code stream-json output: ${line.slice(0, 300)}`, { cause: error });
            }
          }
          queue.end();
        } catch (error) {
          queue.end(error instanceof Error ? error : new Error(String(error)));
          if (error instanceof FrameTooLargeError) {
            // Breaking stdout alone does not stop a worker, especially between turns.
            void child?.stop({ graceful: false }).catch(() => {});
          }
        }
      })();
      return new ClaudeProcess(plan.fingerprint, root, child, relay, queue, readTask, plan.timeoutMs);
    } catch (error) {
      relay?.abort();
      await Promise.allSettled([child?.stop({ graceful: false }), relay?.close()]);
      await rm(root, { recursive: true, force: true });
      throw error;
    }
  }

  isAlive(): boolean {
    return !this.closed && this.child.writable;
  }

  isExpired(now = Date.now()): boolean {
    return now - this.lastUsed >= CLAUDE_PROCESS_IDLE_MS;
  }

  canContinue(input: RunClaudeInput): boolean {
    if (!this.tipHash || input.frames.length === 0) return false;
    return frameHistoryHash(input.frames.slice(0, -1)) === this.tipHash;
  }

  clearExpiryTimer(): void {
    if (this.expiryTimer) clearTimeout(this.expiryTimer);
    this.expiryTimer = undefined;
  }

  /** Mark the worker idle and schedule its close after the cache lifetime. */
  armExpiryTimer(expire: () => void): void {
    this.clearExpiryTimer();
    this.lastUsed = Date.now();
    this.expiryTimer = setTimeout(expire, claudeProcessRemainingLifetime(this.lastUsed));
    this.expiryTimer.unref?.();
  }

  commit(input: RunClaudeInput, message: NativeMessage): boolean {
    // Claude Code executes MCP calls internally before emitting its max-turns
    // result. Our inert MCP response is therefore part of its hidden history,
    // while Pi will append the real tool result. That state is not a faithful
    // continuation and must be discarded; the next request replays from Pi.
    if (message.content.some((block) => block.type === "tool_use")) {
      this.tipHash = undefined;
      return false;
    }
    this.tipHash = frameHistoryHash([
      ...input.frames,
      { type: "assistant", message: { role: "assistant", content: message.content } },
    ]);
    return true;
  }

  /**
   * True once the current turn streamed output or reached the upstream API.
   * A request that arrived but failed our rewriting was never forwarded, so
   * nothing was shown or charged and a cold retry is still safe.
   */
  get startedOutput(): boolean {
    return this.delivered || this.relay.forwarded;
  }

  /** Replay historical frames (with no final query) so a freshly spawned worker is ready for the next turn. */
  async replayPrefix(frames: NativeFrame[], signal?: AbortSignal): Promise<void> {
    if (!this.isAlive()) throw new Error("Claude Code process is no longer available");
    signal?.throwIfAborted();
    const abort = () => { void this.close(true).catch(() => {}); };
    signal?.addEventListener("abort", abort, { once: true });
    try {
      await this.writeFrames(frames, signal);
      this.tipHash = frameHistoryHash(frames);
    } finally {
      signal?.removeEventListener("abort", abort);
    }
  }

  private async writeFrames(frames: NativeFrame[], signal?: AbortSignal): Promise<string | undefined> {
    let turnUuid: string | undefined;
    for (const frame of frames) {
      const uuid = randomUUID();
      const deadline = AbortSignal.timeout(this.timeoutMs);
      const writeSignal = signal ? AbortSignal.any([signal, deadline]) : deadline;
      await this.child.write({ ...frame, uuid }, { signal: writeSignal });
      if (frame.shouldQuery === false) {
        for (;;) {
          const event = await this.queue.next(signal, this.timeoutMs);
          if (!event) throw await this.exitError("Claude Code exited before acknowledging history replay");
          if (event.type === "result") {
            if (event.num_turns !== 0 || event.is_error) {
              throw new Error("Claude Code rejected zero-turn history replay");
            }
            break;
          }
        }
      } else {
        turnUuid = uuid;
      }
    }
    return turnUuid;
  }

  async run(input: RunClaudeInput, continuation: boolean): Promise<RunClaudeOutput> {
    if (!this.isAlive()) throw new Error("Claude Code process is no longer available");
    input.signal?.throwIfAborted();

    let sawMessageStop = false;
    let consumerError: { error: unknown } | undefined;
    this.delivered = false;
    const deliver = (event: AnthropicStreamEvent) => {
      this.delivered = true;
      if (event.type === "message_stop") sawMessageStop = true;
      try {
        input.onEvent?.(event);
      } catch (error) {
        consumerError ??= { error };
        throw error;
      }
    };
    const trace = await requestTrace({ ...process.env, ...input.env });
    const startedAt = Date.now();
    this.relay.beginTurn(
      deliver,
      (body) => rewriteInitialRequest(body, input.frames, input.initialSystemMessages, input.nativeSystemInjections),
      input.betas,
      input.headers,
    );

    const abort = () => { void this.close(true).catch(() => {}); };
    input.signal?.addEventListener("abort", abort, { once: true });
    const assistants: NativeMessage[] = [];
    let result: NativeResult | undefined;
    let nativeError: string | undefined;
    let turnUuid: string | undefined;
    let rateLimit: RateLimitInfo | undefined;
    let traceFailure: string | undefined;

    try {
      const frames = continuation ? input.frames.slice(-1) : input.frames;
      turnUuid = await this.writeFrames(frames, input.signal);

      for (;;) {
        const event = await this.queue.next(input.signal, this.timeoutMs);
        if (!event) throw await this.exitError("Claude Code exited before completing its response");
        if (event.type === "assistant") {
          const error = nativeErrorText(event);
          if (error !== undefined) nativeError = error;
          else assistants.push(event.message);
        } else if (event.type === "result") {
          // A late result from an earlier turn may still sit in the queue.
          if (turnUuid && resultIsForAnotherMessage(event, turnUuid)) continue;
          result = event;
          break;
        } else if (event.type === "rate_limit_event") {
          if (event.rate_limit_info && typeof event.rate_limit_info === "object") {
            rateLimit = event.rate_limit_info;
            try {
              input.onRateLimit?.(rateLimit);
            } catch {}
          }
        } else if (event.type === "stream_event" && !this.relay.used) {
          deliver(event.event);
        }
      }
      await this.relay.settled();
      input.signal?.throwIfAborted();
      if (consumerError) throw consumerError.error;

      let message: NativeMessage | undefined;
      if (this.relay.used) {
        if (this.relay.status !== 200 || !this.relay.capture.complete || !this.relay.capture.message || this.relay.capture.error) {
          let detail = `status ${this.relay.status ?? "unknown"}, capture ${this.relay.capture.complete ? "complete" : "incomplete"}`;
          if (this.relay.failure) detail += `, relay failure ${this.relay.failure}`;
          if (this.relay.denied) detail += `, native retries denied ${this.relay.denied}`;
          const upstreamError = this.relay.errorText();
          if (upstreamError) detail += `, upstream said: ${upstreamError.slice(0, 500)}`;
          if (this.relay.status === 429) {
            const resetsAt = this.relay.planResetAt ?? (rateLimit?.status === "rejected" ? rateLimit.resetsAt : undefined);
            if (typeof resetsAt === "number" && Number.isSafeInteger(resetsAt)) {
              const waitSeconds = Math.ceil(resetsAt - Date.now() / 1000);
              // Reject implausible timestamps, e.g. epoch milliseconds instead of seconds.
              if (waitSeconds > 0 && waitSeconds <= 365 * 24 * 60 * 60) detail += `, retry after ${waitSeconds}s`;
            }
          }
          // Claude Code's native retries are off, so Pi's retry classifier is the
          // only retry left. Word transient failures so it recognizes them.
          if (this.relay.status === 200 && !this.relay.capture.complete && !upstreamError) {
            // A dropped stream with no upstream error is a transport failure.
            throw new Error(`Claude Code upstream stream ended before message_stop (${detail})`);
          }
          if (this.relay.status === undefined && this.relay.upstreamFailed) {
            // The connection to Anthropic failed before any response status.
            throw new Error(`Claude Code upstream connection lost before a response (${detail})`);
          }
          if ((this.relay.status !== undefined && this.relay.status >= 500) ||
              TRANSIENT_STREAM_ERRORS.has(this.relay.capture.errorType ?? "")) {
            // 5xx such as 529 (overloaded) are transient regardless of the body.
            throw new Error(`Claude Code upstream server error (${detail})`);
          }
          throw new Error(`Incomplete Claude Code upstream response (${detail})`);
        }
        message = this.relay.capture.message;
        sawMessageStop = true;
      } else {
        message = assistants.at(-1);
      }

      // Native error assistants are not collected; report their text instead of "Incomplete".
      if (!message && nativeError) throw new Error(`Claude Code API error: ${nativeError}`);
      if (!message || !sawMessageStop || !result) {
        const detail = this.child.stderrTail().trim().slice(-500);
        throw new Error(
          `Incomplete Claude Code response: assistant, message_stop and one result required${detail ? ` (${detail})` : ""}`,
        );
      }

      const nativeFailureHandled = this.relay.denied > 0 || message.stop_reason === "refusal";
      if (nativeError && !nativeFailureHandled) throw new Error(`Claude Code API error: ${nativeError}`);
      const hasTools = message.content.some((block) => block.type === "tool_use");
      const maxTurnsBoundary = hasTools && result.subtype === "error_max_turns";
      if (!maxTurnsBoundary && !nativeFailureHandled && (result.is_error || result.subtype !== "success")) {
        throw new Error(`Claude Code request failed: ${result.subtype ?? "unknown result"}`);
      }

      const usage = message.usage ?? result.usage;
      if (!usage || typeof usage.input_tokens !== "number" || typeof usage.output_tokens !== "number") {
        throw new Error("Claude Code response did not include complete token usage");
      }

      // The response is already charged at this point, but stopping here keeps
      // Pi's agent loop from issuing more requests against usage credits.
      if (chargedToUsageCredits(rateLimit) && !usageCreditsAllowed({ ...process.env, ...input.env })) {
        throw usageCreditsChargeError(rateLimit);
      }

      return {
        message,
        result,
        usage,
        exitCode: this.child.exitCode ?? 0,
        relay: {
          upstreamRequests: Number(this.relay.used),
          blockedRequests: this.relay.denied,
          requestId: this.relay.requestId,
        },
        initialSystemMessages:
          input.initialSystemMessages ?? deriveInitialSystemMessages(this.relay.originalRequestBody),
        rateLimit,
      };
    } catch (error) {
      traceFailure = error instanceof Error ? error.message : String(error);
      // The relay records callback throws as capture failures; preserve the original consumer error.
      if (consumerError) {
        traceFailure = consumerError.error instanceof Error ? consumerError.error.message : String(consumerError.error);
        throw consumerError.error;
      }
      if (
        !input.signal?.aborted &&
        rateLimit?.status === "rejected" &&
        !chargedToUsageCredits(rateLimit) &&
        !(error instanceof Error && error.message.startsWith("Claude quota exceeded"))
      ) {
        const quotaError = quotaExceededError(rateLimit, error instanceof Error ? error.message : String(error));
        traceFailure = quotaError.message;
        throw quotaError;
      }
      throw error;
    } finally {
      input.signal?.removeEventListener("abort", abort);
      if (trace) {
        trace.record({
          at: new Date().toISOString(),
          sessionId: input.sessionId,
          continuation,
          durationMs: Date.now() - startedAt,
          outcome: traceFailure === undefined ? "ok" : "error",
          // The text can quote an upstream error body, so only its kind is kept.
          error: traceFailure === undefined ? undefined : trace.describeError(traceFailure),
          request: trace.describe(this.relay.originalRequestBody),
          forwarded: trace.describe(this.relay.requestBody),
          response: {
            status: this.relay.status,
            requestId: this.relay.requestId,
            errorType: this.relay.capture.errorType,
            complete: this.relay.capture.complete,
            usage: usageSummary(this.relay.capture.message?.usage),
          },
          relay: {
            denials: this.relay.denied,
            upstreamFailed: this.relay.upstreamFailed,
            planResetAt: this.relay.planResetAt,
            failure: this.relay.failure,
          },
        });
      }
      this.relay.finishTurn();
    }
  }

  close(force = false): Promise<void> {
    if (this.closing) {
      // A cancellation can arrive while a graceful EOF shutdown is underway.
      if (force) void this.child.stop({ graceful: false }).catch(() => {});
      return this.closing;
    }
    this.closed = true;
    this.clearExpiryTimer();
    this.relay.abort();
    return this.closing = (async () => {
      try {
        await Promise.allSettled([
          this.readTask,
          // A forced stop skips both cooperative phases, so the grace only shapes
          // an ordinary close: EOF, then SIGTERM, then SIGKILL.
          this.child.stop({ graceful: !force, graceMs: CLAUDE_COOPERATIVE_GRACE_MS }),
        ]);
      } finally {
        // The relay must close even when the child already exited: a relay left
        // listening keeps Pi's process alive after the session ends.
        await this.relay.close().catch(() => {});
        await rm(this.root, { recursive: true, force: true });
      }
    })();
  }

  private async exitError(fallback: string): Promise<Error> {
    // Stdout can end before the process exits, so wait briefly for the real exit.
    // Never stop the worker from here: close() owns shutdown, and a SIGTERM sent
    // by a diagnostic would replace the failure that ended stdout with its own
    // signal, while dropping the exit code and stderr tail that explain it.
    const outcome = await within(this.child.closed, CLAUDE_EXIT_REPORT_MS);
    const detail = this.child.stderrTail().trim().slice(-500);
    if (!outcome) {
      return new Error(`${fallback} (no exit within ${CLAUDE_EXIT_REPORT_MS} ms${detail ? `; stderr: ${detail}` : ""})`);
    }
    if (outcome.error) return outcome.error;
    if (outcome.signal) return new Error(`${fallback} (killed by ${outcome.signal}${detail ? `; stderr: ${detail}` : ""})`);
    return new Error(`${fallback} (exit ${outcome.code ?? "unknown"}${detail ? `: ${detail}` : ""})`);
  }
}

interface AcquiredProcess {
  worker: ClaudeProcess;
  retained: boolean;
  continuation: boolean;
  sessionId?: string;
}

interface PendingPrewarm {
  fingerprint: string;
  tipHash: string;
  createdAt: number;
  claimed: boolean;
  controller: AbortController;
  promise: Promise<ClaudeProcess | undefined>;
}

const processCache = new Map<string, ClaudeProcess>();
const prewarming = new Map<string, PendingPrewarm>();

interface PendingSpawn {
  /**
   * Set when the session closes while its child is still booting. That close
   * cannot reach the child, which is not in the cache yet, so the worker must
   * not be cached when it lands: its cleanup already ran, and caching it would
   * leave a worker and its listening relay owned by nothing.
   */
  cancelled: boolean;
}

/**
 * Cold spawns in flight, by cache key. A spawn runs outside the manager lock —
 * it probes auth, binds a relay, and starts a child — so its slot is reserved
 * here instead of being held by the lock. At most one spawn per key exists: a
 * request that finds its session already booting gets a one-shot worker rather
 * than a second reservation.
 */
const spawning = new Map<string, PendingSpawn>();
let managerTail: Promise<void> = Promise.resolve();

/** Slots that are warm, prewarming, or about to be occupied by a booting child. */
function retainedSlots(): number {
  return processCache.size + prewarming.size + spawning.size;
}

function reserveSlot(key: string): PendingSpawn {
  const pending: PendingSpawn = { cancelled: false };
  spawning.set(key, pending);
  return pending;
}

function releaseSlot(key: string, pending: PendingSpawn): void {
  if (spawning.get(key) === pending) spawning.delete(key);
}

/**
 * Make a retained slot available, evicting idle workers only when eviction can
 * actually free one. A reservation belongs to a child that is already booting
 * and cannot be evicted, so when reservations alone fill the cap, evicting a
 * warm worker of another session would lose it and gain nothing.
 */
function claimSlot(evicted: ClaudeProcess[]): boolean {
  for (const session of deadCachedSessions(processCache)) {
    const dead = processCache.get(session);
    processCache.delete(session);
    if (dead) evicted.push(dead);
  }
  if (retainedSlots() < MAX_CACHED_CLAUDE_PROCESSES) return true;
  if (spawning.size >= MAX_CACHED_CLAUDE_PROCESSES) return false;
  makeRoomForWorker(evicted);
  return retainedSlots() < MAX_CACHED_CLAUDE_PROCESSES;
}

async function withManagerLock<T>(operation: () => Promise<T> | T): Promise<T> {
  const previous = managerTail;
  let release!: () => void;
  managerTail = new Promise<void>((resolve) => (release = resolve));
  await previous;
  try {
    return await operation();
  } finally {
    release();
  }
}

async function expireProcess(sessionId: string, worker: ClaudeProcess): Promise<void> {
  const expired = await withManagerLock(() => {
    if (processCache.get(sessionId) !== worker || worker.busy || !worker.isExpired()) return false;
    processCache.delete(sessionId);
    return true;
  });
  if (expired) await worker.close();
}

/** Drop a worker from the warm cache (if it is still there) and close it. */
async function discardProcess(acquired: AcquiredProcess, force = false): Promise<void> {
  const { sessionId, worker } = acquired;
  if (sessionId && processCache.get(sessionId) === worker) {
    await withManagerLock(() => {
      if (processCache.get(sessionId) === worker) processCache.delete(sessionId);
    });
  }
  await worker.close(force);
}

/** Drop a worker from the cache now and close it without delaying the turn's reply. */
function discardProcessInBackground(acquired: AcquiredProcess): void {
  const { sessionId, worker } = acquired;
  if (sessionId && processCache.get(sessionId) === worker) processCache.delete(sessionId);
  void worker.close().catch(() => {});
}

function abortPrewarm(pending: PendingPrewarm): void {
  pending.controller.abort();
  void pending.promise.then((worker) => worker?.close());
}

/** Cache keys whose worker can no longer serve, so eviction does not count them. */
export function deadCachedSessions(cache: ReadonlyMap<string, { isAlive(): boolean }>): string[] {
  return [...cache].filter(([, worker]) => !worker.isAlive()).map(([session]) => session);
}

/**
 * Evict idle cached or prewarming workers until total retained slots fit below
 * the cap, appending evicted workers to `evicted` instead of closing them.
 *
 * A close waits for the child to exit — stdin EOF, then a SIGTERM grace period —
 * and this runs inside the manager lock that a turn's spawn also needs, so
 * awaiting it made one session's reply wait on another session's shutdown.
 * Callers close the returned workers after releasing the lock. The slot is
 * released here, so a closing worker is simply no longer retained.
 */
function makeRoomForWorker(evicted: ClaudeProcess[]): void {
  // A worker whose child exited cannot serve anything, but it still occupies a
  // slot and its `lastUsed` can make eviction close a live, older worker of
  // another session instead — the exact cache miss this cache exists to avoid.
  for (const session of deadCachedSessions(processCache)) {
    const dead = processCache.get(session);
    processCache.delete(session);
    if (dead) evicted.push(dead);
  }
  while (retainedSlots() >= MAX_CACHED_CLAUDE_PROCESSES) {
    const oldestPrewarm = [...prewarming.entries()].sort((left, right) => left[1].createdAt - right[1].createdAt)[0];
    const oldestIdle = [...processCache.entries()]
      .filter(([, worker]) => !worker.busy)
      .sort((left, right) => left[1].lastUsed - right[1].lastUsed)[0];
    if (!oldestPrewarm && !oldestIdle) break;
    if (oldestPrewarm && (!oldestIdle || oldestPrewarm[1].createdAt <= oldestIdle[1].lastUsed)) {
      prewarming.delete(oldestPrewarm[0]);
      abortPrewarm(oldestPrewarm[1]);
    } else if (oldestIdle) {
      processCache.delete(oldestIdle[0]);
      evicted.push(oldestIdle[1]);
    }
  }
}

/** Close workers evicted under the manager lock, now that the lock is released. */
async function closeEvicted(evicted: ClaudeProcess[]): Promise<void> {
  if (evicted.length === 0) return;
  await Promise.allSettled(evicted.map((worker) => worker.close()));
}

function awaitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error("Claude Code request aborted"));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? new Error("Claude Code request aborted"));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error) => {
        signal.removeEventListener("abort", onAbort);
        reject(error);
      },
    );
  });
}

/**
 * After a tool_use turn discards its tainted worker, start booting and
 * pre-replaying a clean replacement while Pi executes the requested tool(s).
 */
async function startPrewarm(
  sessionId: string,
  input: RunClaudeInput,
  plan: ClaudeLaunchPlan,
  message: NativeMessage,
): Promise<void> {
  const prefixFrames: NativeFrame[] = [
    ...input.frames.map((frame): NativeFrame => (frame.type === "user" ? { ...frame, shouldQuery: false as const } : frame)),
    { type: "assistant", message: { role: "assistant", content: message.content } },
  ];
  const tipHash = frameHistoryHash(prefixFrames);

  const scheduling: ClaudeProcess[] = [];
  await withManagerLock(async () => {
    if (processCache.has(sessionId)) return;
    const previous = prewarming.get(sessionId);
    if (previous) {
      prewarming.delete(sessionId);
      abortPrewarm(previous);
    }
    if (!claimSlot(scheduling)) return;

    const controller = new AbortController();
    const prewarmInput: RunClaudeInput = {
      ...input,
      signal: controller.signal,
      onEvent: undefined,
      onRateLimit: undefined,
    };
    const promise = (async (): Promise<ClaudeProcess | undefined> => {
      let worker: ClaudeProcess | undefined;
      try {
        worker = await ClaudeProcess.create(prewarmInput, plan);
        await worker.replayPrefix(prefixFrames, controller.signal);
        if (controller.signal.aborted || !worker.isAlive() || worker.isExpired()) {
          await worker.close();
          return undefined;
        }
        return worker;
      } catch {
        await worker?.close();
        return undefined;
      }
    })();

    const pending: PendingPrewarm = {
      fingerprint: plan.fingerprint,
      tipHash,
      createdAt: Date.now(),
      claimed: false,
      controller,
      promise,
    };
    prewarming.set(sessionId, pending);

    void promise.then(async (worker) => {
      const stored: ClaudeProcess[] = [];
      const store = await withManagerLock(async () => {
        if (pending.claimed) return true;
        if (prewarming.get(sessionId) !== pending) return false;
        prewarming.delete(sessionId);
        if (!worker || !worker.isAlive() || worker.isExpired() || processCache.has(sessionId)) return false;
        if (!claimSlot(stored)) return false;
        processCache.set(sessionId, worker);
        worker.armExpiryTimer(() => {
          void expireProcess(sessionId, worker);
        });
        return true;
      });
      // Already off the reply path: this runs from the prewarm promise.
      await closeEvicted(stored);
      if (!store) await worker?.close();
    });
  });
  // Never hold a reply on an evicted worker's shutdown; its slot is already free.
  void closeEvicted(scheduling);
}

async function acquireProcess(input: RunClaudeInput, plan: ClaudeLaunchPlan): Promise<AcquiredProcess> {
  const sessionId = input.sessionId;
  const expectedPrefix = sessionId && input.frames.length > 0 ? frameHistoryHash(input.frames.slice(0, -1)) : undefined;

  // Claim a matching in-flight prewarm (or cancel a stale one) before waiting
  // outside the manager lock so other sessions are never blocked.
  const claimed = await withManagerLock(() => {
    if (!sessionId) return undefined;
    const pending = prewarming.get(sessionId);
    if (!pending) return undefined;
    const cached = processCache.get(sessionId);
    if (cached?.busy) return undefined;
    prewarming.delete(sessionId);
    if (pending.fingerprint === plan.fingerprint && expectedPrefix === pending.tipHash) {
      pending.claimed = true;
      return pending;
    }
    abortPrewarm(pending);
    return undefined;
  });

  if (claimed && sessionId) {
    let prewarmed: ClaudeProcess | undefined;
    try {
      prewarmed = await awaitWithSignal(claimed.promise, input.signal);
    } catch (error) {
      abortPrewarm(claimed);
      throw error;
    }
    if (prewarmed && prewarmed.isAlive() && !prewarmed.isExpired() && prewarmed.canContinue(input)) {
      const replacing: ClaudeProcess[] = [];
      const adopted = await withManagerLock(async () => {
        const cached = processCache.get(sessionId);
        if (cached) {
          if (cached.busy) return undefined;
          processCache.delete(sessionId);
          replacing.push(cached);
        }
        prewarmed!.busy = true;
        const retained = claimSlot(replacing);
        if (retained) processCache.set(sessionId, prewarmed!);
        return { worker: prewarmed!, retained, continuation: true, sessionId };
      });
      void closeEvicted(replacing);
      if (adopted) return adopted;
    }
    await prewarmed?.close();
  }

  const replacing: ClaudeProcess[] = [];
  const reserved = await withManagerLock(
    (): { continuation?: ClaudeProcess; key: string; retain: boolean; reservation?: PendingSpawn } => {
      const cached = sessionId ? processCache.get(sessionId) : undefined;
      if (cached && !cached.busy) {
        cached.clearExpiryTimer();
        if (
          cached.isAlive() &&
          !cached.isExpired() &&
          cached.fingerprint === plan.fingerprint &&
          cached.canContinue(input)
        ) {
          cached.busy = true;
          return { continuation: cached, key: "", retain: false };
        }
        processCache.delete(sessionId!);
        replacing.push(cached);
      }

      // A concurrent request must not mutate the cached conversation. It gets a
      // one-shot process, as does a request without Pi's stable session ID and one
      // whose slot is already reserved by a cold spawn that is still booting.
      const key = sessionId ?? "";
      const retain = !!sessionId && !cached?.busy && !spawning.has(key);
      const reservation = retain && claimSlot(replacing) ? reserveSlot(key) : undefined;
      return { key, retain, reservation };
    },
  );
  void closeEvicted(replacing);
  if (reserved.continuation) {
    return { worker: reserved.continuation, retained: true, continuation: true, sessionId };
  }

  // Boot the child outside the manager lock. An auth probe, a relay bind, and a
  // process spawn take long enough that holding the lock here made one session's
  // turn wait for another session's worker to start; the slot reserved above
  // keeps the cache cap honest while the child boots.
  const reservation = reserved.reservation;
  let worker: ClaudeProcess;
  try {
    worker = await ClaudeProcess.create(input, plan);
  } catch (error) {
    if (reservation) await withManagerLock(() => releaseSlot(reserved.key, reservation));
    throw error;
  }
  worker.busy = true;
  try {
    return await withManagerLock((): AcquiredProcess => {
      let retained = false;
      if (reservation) {
        // The reservation already held the slot, so registration cannot exceed
        // the cap. A session that closed while this child booted must not be
        // cached: its cleanup already ran, so the caller closes this worker.
        const cancelled = reservation.cancelled;
        releaseSlot(reserved.key, reservation);
        retained = !cancelled;
      } else if (reserved.retain && retainedSlots() < MAX_CACHED_CLAUDE_PROCESSES) {
        retained = true;
      }
      // A prewarm that finished while this child booted already owns the slot;
      // caching this worker over it would leave that one unreachable and never closed.
      if (retained && processCache.has(sessionId!)) retained = false;
      if (retained) processCache.set(sessionId!, worker);
      return { worker, retained, continuation: false, sessionId };
    });
  } catch (error) {
    // Nothing the callback can throw today, but a child spawned outside the
    // lock must not be orphaned with its relay still listening if that changes.
    if (reservation) await withManagerLock(() => releaseSlot(reserved.key, reservation));
    await worker.close(true);
    throw error;
  }
}

/** Close warm Claude processes for one Pi session, or all sessions. */
export async function closeClaudeProcesses(sessionId?: string): Promise<void> {
  const { workers, pending } = await withManagerLock(() => {
    // A child that is still booting is not in the cache yet, so it cannot be
    // closed here. Marking it abandoned keeps the worker that lands from being
    // cached after its session was already cleaned up.
    if (sessionId) {
      const booting = spawning.get(sessionId);
      if (booting) booting.cancelled = true;
    } else {
      for (const booting of spawning.values()) booting.cancelled = true;
    }
    if (sessionId) {
      const worker = processCache.get(sessionId);
      processCache.delete(sessionId);
      const prewarm = prewarming.get(sessionId);
      prewarming.delete(sessionId);
      return { workers: worker ? [worker] : [], pending: prewarm ? [prewarm] : [] };
    }
    const allWorkers = [...processCache.values()];
    processCache.clear();
    const allPending = [...prewarming.values()];
    prewarming.clear();
    return { workers: allWorkers, pending: allPending };
  });
  for (const item of pending) item.controller.abort();
  const prewarmed = await Promise.allSettled(pending.map((item) => item.promise));
  const extra = prewarmed.flatMap((result) => (result.status === "fulfilled" && result.value ? [result.value] : []));
  await Promise.allSettled([...workers, ...extra].map((worker) => worker.close(worker.busy)));
}

/** Test/debug visibility without exposing child processes themselves. */
export function cachedClaudeProcessCount(): number {
  return processCache.size + prewarming.size;
}

/** How many children are booting, so a test can observe the slot reservation. */
export function pendingSpawnCount(): number {
  return spawning.size;
}

registerSessionResourceCleanup((sessionId) => {
  void closeClaudeProcesses(sessionId);
  // The last turn is often the failing one, so its trace line must land.
  void flushTraces();
});

export async function runClaudeRequest(input: RunClaudeInput): Promise<RunClaudeOutput> {
  input.signal?.throwIfAborted();
  const plan = launchPlan(input);
  const acquired = await acquireProcess(input, plan);
  try {
    const output = await acquired.worker.run(input, acquired.continuation);
    const stable = acquired.worker.commit(input, output.message);
    if (
      stable &&
      acquired.retained &&
      acquired.sessionId &&
      processCache.get(acquired.sessionId) === acquired.worker
    ) {
      acquired.worker.busy = false;
      acquired.worker.armExpiryTimer(() => {
        void expireProcess(acquired.sessionId!, acquired.worker);
      });
    } else {
      // Don't hold the reply while the worker flushes telemetry and exits.
      discardProcessInBackground(acquired);
      if (
        acquired.retained &&
        acquired.sessionId &&
        !input.signal?.aborted &&
        output.message.content.some((block) => block.type === "tool_use")
      ) {
        await startPrewarm(acquired.sessionId, input, plan, output.message);
      }
    }
    return output;
  } catch (error) {
    await discardProcess(acquired, true);
    // A warm process can hold stale hidden state. If it failed before streaming
    // or reaching the API, nothing was shown or charged, so replay once on a fresh process.
    if (
      !(error instanceof FrameTooLargeError) &&
      acquired.continuation && !acquired.worker.startedOutput && !input.signal?.aborted
    ) {
      return runClaudeRequest(input);
    }
    throw error;
  }
}
