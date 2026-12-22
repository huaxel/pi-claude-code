/**
 * Guards against requests silently moving from Claude plan limits to
 * pay-as-you-go usage credits (formerly "extra usage").
 */

import { envFlagEnabled } from "./env.ts";

export const ALLOW_USAGE_CREDITS_ENV = "PI_CLAUDE_CODE_ALLOW_USAGE_CREDITS";

/** Claude Code's `rate_limit_event.rate_limit_info`, as far as this extension relies on it. */
export interface RateLimitWindow {
  utilization?: number;
  resetsAt?: number;
}

export interface RateLimitInfo {
  status?: string;
  rateLimitType?: string;
  resetsAt?: number;
  utilization?: number;
  overageStatus?: string;
  overageResetsAt?: number;
  overageDisabledReason?: string;
  isUsingOverage?: boolean;
  /** Set when the request was billed to overage even if `isUsingOverage` is not. */
  overageInUse?: boolean;
  unifiedWindows?: Record<string, RateLimitWindow | undefined>;
  [key: string]: unknown;
}

// Anthropic rejects or reroutes requests it classifies as third-party app
// usage with these messages. Every message we produce contains "billing" so
// Pi's retry classifier treats it as a non-retryable account error.
const USAGE_CREDITS_REJECTION =
  /third-party apps now draw from your extra usage|out of extra usage|draws? from your usage credits/iu;

export function usageCreditsAllowed(env: Record<string, string | undefined>): boolean {
  return envFlagEnabled(env[ALLOW_USAGE_CREDITS_ENV]);
}

/** Whether Claude Code reports this request as billed to usage credits. */
export function chargedToUsageCredits(info: RateLimitInfo | undefined): info is RateLimitInfo {
  return info?.isUsingOverage === true || info?.overageInUse === true;
}

export function usageCreditsChargeError(info: RateLimitInfo): Error {
  return new Error(
    "Claude Code billing: this request was charged to Claude usage credits instead of your plan limits " +
      `(rate limit status ${info.status ?? "unknown"}${info.rateLimitType ? `, ${info.rateLimitType}` : ""}). ` +
      "Pi stopped so further requests are not charged. To stay on plan limits only, turn off usage credits at " +
      `claude.ai/settings/usage. To allow usage credits, set ${ALLOW_USAGE_CREDITS_ENV}=1.`,
  );
}

/** Rewrite an Anthropic usage-credit rejection into an actionable, non-retryable error. */
export function describeUsageCreditsRejection(message: string): string | undefined {
  if (!USAGE_CREDITS_REJECTION.test(message)) return undefined;
  return (
    "Claude Code billing: Anthropic did not accept this request on your Claude plan limits and wants to charge " +
    "it to usage credits. This happens when your plan limit is used up, or when Anthropic classifies the " +
    "request as third-party app usage. Pi will not retry it. Original error: " +
    message
  );
}

/** Word an exhausted plan window so both Pi's retry classifier and fallback chains recognize it. */
export function quotaExceededError(info: RateLimitInfo, failure?: string): Error {
  const kind = info.rateLimitType ? ` (${info.rateLimitType})` : "";
  const resets =
    typeof info.resetsAt === "number" && Number.isFinite(info.resetsAt)
      ? ` — resets ${new Date(info.resetsAt * 1000).toLocaleTimeString()}`
      : "";
  const detail = failure ? `: ${failure}` : "";
  return new Error(`Claude quota exceeded — rate limit${kind}${resets}${detail}`);
}
