/**
 * Where AI chat sends model requests (ADR-034 amendment A1, 2026-12-13).
 *
 * Default: Anthropic (https://api.anthropic.com). Set W4H_AI_BASE_URL to a model server that
 * speaks the Anthropic Messages API (for example Ollama, or a LiteLLM proxy in front of a local
 * model) to keep every AI request on the site's own machine or network. Then:
 *   - W4H_AI_MODEL lists the model ids to offer (comma-separated; the first is the default).
 *   - W4H_AI_API_KEY is sent if the server needs one; otherwise a placeholder is sent.
 *   - Anthropic keys (platform or lab) are never sent to that server.
 *   - Token quotas do not apply (the site pays nothing per token); usage is still recorded.
 * The PHI filter, the agent's tools and its read-only database role are unchanged.
 */
export const ANTHROPIC_BASE_URL = 'https://api.anthropic.com';
export const LOCAL_KEY_PLACEHOLDER = 'local';

export function aiBaseUrl() {
  const raw = String(process.env.W4H_AI_BASE_URL || '').trim().replace(/\/+$/, '');
  return raw || ANTHROPIC_BASE_URL;
}

/** True when requests go to a model server other than Anthropic's. */
export function isLocalAi() {
  try {
    return new URL(aiBaseUrl()).hostname !== new URL(ANTHROPIC_BASE_URL).hostname;
  } catch {
    return false;
  }
}

export function aiProvider() {
  return isLocalAi() ? 'local' : 'anthropic';
}

/** Host and port of the local model server, for Settings (no path, no credentials). */
export function aiServerHost() {
  if (!isLocalAi()) return null;
  try {
    return new URL(aiBaseUrl()).host;
  } catch {
    return null;
  }
}

export function aiMessagesUrl() {
  return `${aiBaseUrl()}/v1/messages`;
}

export function aiModelsUrl() {
  return `${aiBaseUrl()}/v1/models`;
}

/** Model ids offered with a local server, from W4H_AI_MODEL (comma-separated). */
export function localModelIds() {
  return String(process.env.W4H_AI_MODEL || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

export function localModels() {
  return localModelIds().map((id) => ({ id, name: id, description: 'Local model on this site' }));
}

/** Key sent to the local server: W4H_AI_API_KEY, else a placeholder (most local servers ignore it). */
export function localApiKey() {
  return String(process.env.W4H_AI_API_KEY || '').trim() || LOCAL_KEY_PLACEHOLDER;
}
