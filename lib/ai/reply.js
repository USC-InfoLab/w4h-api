/**
 * Replies may end with a ```suggestions block (follow-up questions the app shows as buttons).
 * It is UI only: strip it, finished or cut short by Stop, before scanning or replaying history.
 */
const SUGGESTIONS_RE = /```suggestions\b[\s\S]*?(?:```|$)/gi;

export function stripSuggestions(text) {
  return String(text || '').replace(SUGGESTIONS_RE, '').trim();
}

/** Rough token count, used only when a stopped answer has no final usage from the provider. */
export function estimateTokens(text) {
  return Math.ceil(String(text || '').length / 4);
}
