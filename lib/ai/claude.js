import { createHash } from 'node:crypto';
import { aiMessagesUrl, aiModelsUrl, isLocalAi, localModels } from './provider.js';

// Anthropic by default; a local model server when W4H_AI_BASE_URL is set (provider.js).
const ANTHROPIC_VERSION = '2026-10-21';

/** Messages API `output_config.effort` (https://platform.claude.com/docs/en/build-with-claude/effort). */
export const CLAUDE_EFFORT_LEVELS = [
  { id: 'low', name: 'Low' },
  { id: 'medium', name: 'Medium' },
  { id: 'high', name: 'High' },
  { id: 'xhigh', name: 'Extra high' },
  { id: 'max', name: 'Max' },
];

/** Valid effort, or null to omit (model default). False if the client sent an unknown value. */
export function resolveChatEffort(id) {
  const wanted = String(id || '').trim().toLowerCase();
  if (!wanted || wanted === 'default') return null;
  return CLAUDE_EFFORT_LEVELS.some((e) => e.id === wanted) ? wanted : false;
}

function withEffort(body, effort) {
  // Local model servers do not know `output_config`; leave it out there.
  if (effort && !isLocalAi()) body.output_config = { effort };
  return body;
}

function claudeHttpError(res, body) {
  const detail = body?.error?.message || body?.error || res.statusText;
  const err = new Error(`Claude request failed (${res.status}): ${detail}`);
  err.status = res.status >= 400 && res.status < 600 ? res.status : 502;
  return err;
}

function finalizeContentBlocks(blocks) {
  return blocks.filter(Boolean).map((block) => {
    const out = { ...block };
    if (out.type === 'tool_use' && out._json) {
      try { out.input = JSON.parse(out._json); } catch { /* keep input */ }
    }
    delete out._json;
    return out;
  });
}

async function readClaudeSse(res, { onText, onThinking, onUsage, progress } = {}) {
  let modelOut = null;
  let inputTokens = 0;
  let outputTokens = 0;
  let stopReason = null;
  let sawStop = false;
  const blocks = [];
  let buffer = '';
  const reader = res.body.getReader();
  const decoder = new TextDecoder();

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop() || '';
    for (const raw of events) {
      const dataLine = raw.split('\n').find((l) => l.startsWith('data:'));
      if (!dataLine) continue;
      let evt;
      try {
        evt = JSON.parse(dataLine.slice(5).trim());
      } catch {
        continue;
      }
      if (evt.type === 'message_start') {
        modelOut = evt.message?.model || modelOut;
        inputTokens = evt.message?.usage?.input_tokens ?? inputTokens;
        onUsage?.({ input_tokens: inputTokens });
      } else if (evt.type === 'content_block_start') {
        const start = evt.content_block || {};
        blocks[evt.index] = {
          ...start,
          text: start.text || '',
          thinking: start.thinking || '',
          _json: '',
        };
        if (start.type === 'thinking') progress?.thinking();
        if (start.type === 'tool_use') progress?.start(start.name);
      } else if (evt.type === 'content_block_delta') {
        const delta = evt.delta || {};
        const block = blocks[evt.index] || (blocks[evt.index] = { type: 'text', text: '', thinking: '', _json: '' });
        if (delta.type === 'text_delta') {
          block.text = (block.text || '') + (delta.text || '');
          if (delta.text) onText?.(delta.text);
        } else if (delta.type === 'thinking_delta') {
          block.thinking = (block.thinking || '') + (delta.thinking || '');
          if (delta.thinking) onThinking?.(delta.thinking);
        } else if (delta.type === 'input_json_delta') {
          block._json = (block._json || '') + (delta.partial_json || '');
          progress?.delta(delta.partial_json);
        }
      } else if (evt.type === 'content_block_stop') {
        progress?.stop();
        const block = blocks[evt.index];
        if (block?.type === 'tool_use' && block._json) {
          try { block.input = JSON.parse(block._json); } catch { /* keep */ }
        }
        if (block) delete block._json;
      } else if (evt.type === 'message_delta') {
        stopReason = evt.delta?.stop_reason || stopReason;
        outputTokens = evt.usage?.output_tokens ?? outputTokens;
      } else if (evt.type === 'message_stop') {
        sawStop = true;
      } else if (evt.type === 'error') {
        const err = new Error(evt.error?.message || 'Claude stream error');
        err.status = 502;
        throw err;
      }
    }
  }

  const text = blocks.filter((b) => b?.type === 'text').map((b) => b.text || '').join('\n');
  if (!sawStop) {
    const err = new Error('Claude stream ended without message_stop (connection dropped mid-reply)');
    err.status = 502;
    err.partialText = text;
    throw err;
  }
  return {
    content: finalizeContentBlocks(blocks),
    stop_reason: stopReason,
    model: modelOut,
    text,
    usage: { input_tokens: inputTokens, output_tokens: outputTokens },
  };
}

const MODEL_LIST_TTL_MS = 60 * 60 * 1000;
const modelInspectCache = new Map();
const modelInspectInflight = new Map();

/** Family cost bands, most expensive first. */
const MODEL_COST_TIER = { fable: 0, opus: 1, sonnet: 2, haiku: 3 };

function modelCostTier(id) {
  const s = String(id || '').toLowerCase();
  if (s.includes('haiku')) return MODEL_COST_TIER.haiku;
  if (s.includes('sonnet')) return MODEL_COST_TIER.sonnet;
  if (s.includes('fable')) return MODEL_COST_TIER.fable;
  if (s.includes('opus')) return MODEL_COST_TIER.opus;
  return 4;
}

function modelVersionParts(id) {
  return String(id || '').match(/\d+/g)?.map(Number) || [];
}

/** Most expensive family first; within a family, newer version/date first. */
export function sortClaudeModelsByCost(models) {
  return [...models].sort((a, b) => {
    const ta = modelCostTier(a.id);
    const tb = modelCostTier(b.id);
    if (ta !== tb) return ta - tb;
    const va = modelVersionParts(a.id);
    const vb = modelVersionParts(b.id);
    const n = Math.max(va.length, vb.length);
    for (let i = 0; i < n; i += 1) {
      const da = va[i] ?? 0;
      const db = vb[i] ?? 0;
      if (da !== db) return db - da;
    }
    return String(a.id).localeCompare(String(b.id));
  });
}

/** Used when Anthropic cannot be reached or the key is missing/invalid. */
export const CLAUDE_MODEL_CATALOG = sortClaudeModelsByCost([
  { id: 'claude-fable-5-2', name: 'Claude Fable 5.2' },
  { id: 'claude-haiku-5-5', name: 'Claude Haiku 5.5' },
  { id: 'claude-haiku-4-5-20251001', name: 'Claude Haiku 4.5' },
  { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' },
  { id: 'claude-sonnet-5', name: 'Claude Sonnet 5' },
  { id: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
  { id: 'claude-opus-5', name: 'Claude Opus 5' },
]);

function anthropicHeaders(apiKey) {
  const headers = {
    'content-type': 'application/json',
    'x-api-key': apiKey,
    'anthropic-version': ANTHROPIC_VERSION,
  };
  // Some local servers (LiteLLM, vLLM) read a bearer token instead of x-api-key.
  if (isLocalAi()) headers.authorization = `Bearer ${apiKey}`;
  return headers;
}

function displayNameForModel(id, apiName) {
  if (apiName) return apiName;
  const hit = CLAUDE_MODEL_CATALOG.find((m) => m.id === id);
  if (hit) return hit.name;
  return id;
}

/** One line per family for the chat's model menu, like Claude Code's picker. */
const MODEL_DESCRIPTIONS = {
  fable: 'Most capable, for the hardest problems · highest cost',
  opus: 'For complex work: analyses, drafting importers and SQL',
  sonnet: 'Best for everyday questions and project work',
  haiku: 'Fastest and lowest cost, for quick answers',
};

function modelFamily(id) {
  const s = String(id || '').toLowerCase();
  return Object.keys(MODEL_DESCRIPTIONS).find((f) => s.includes(f)) || '';
}

/** Adds `description`; a family's older versions say so (the list is newest first per family). */
export function describeChatModels(models) {
  const seen = new Set();
  return models.map((m) => {
    const fam = modelFamily(m.id);
    if (!fam) return m;
    const description = seen.has(fam) ? 'Earlier version' : MODEL_DESCRIPTIONS[fam];
    seen.add(fam);
    return { ...m, description };
  });
}

function withPlatformDefault(models, extraId) {
  // Local: offer only the models the site configured, in its order (first = default).
  if (isLocalAi()) return localModels();
  const rows = Array.isArray(models) ? [...models] : [];
  const extra = String(extraId || '').trim();
  if (extra && !rows.some((m) => m.id === extra)) {
    rows.push({ id: extra, name: displayNameForModel(extra) });
  }
  return describeChatModels(sortClaudeModelsByCost(rows));
}

function inspectCacheId(apiKey) {
  return createHash('sha256').update(String(apiKey || '')).digest('hex');
}

async function probeAnthropicKey(key) {
  try {
    const res = await fetch(aiModelsUrl(), {
      headers: anthropicHeaders(key),
      signal: AbortSignal.timeout(8000),
    });
    if (res.status === 401 || res.status === 403) {
      const body = await res.json().catch(() => ({}));
      const detail = body?.error?.message || 'Anthropic rejected this key.';
      return { status: 'invalid', detail, models: CLAUDE_MODEL_CATALOG };
    }
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const detail = body?.error?.message || `Anthropic returned ${res.status}`;
      return { status: 'unreachable', detail, models: CLAUDE_MODEL_CATALOG };
    }
    const body = await res.json().catch(() => ({}));
    const rows = [...(Array.isArray(body.data) ? body.data : [])];
    let hasMore = !!body.has_more;
    let afterId = body.last_id;
    for (let page = 0; hasMore && afterId && page < 4; page += 1) {
      const more = await fetch(`${aiModelsUrl()}?after_id=${encodeURIComponent(afterId)}`, {
        headers: anthropicHeaders(key),
        signal: AbortSignal.timeout(8000),
      });
      if (!more.ok) break;
      const extra = await more.json().catch(() => ({}));
      if (Array.isArray(extra.data)) rows.push(...extra.data);
      hasMore = !!extra.has_more;
      afterId = extra.last_id;
    }
    const models = [];
    const seen = new Set();
    for (const row of rows) {
      const id = String(row.id || row.model || '').trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      models.push({ id, name: displayNameForModel(id, row.display_name) });
    }
    return {
      status: 'live',
      detail: null,
      models: models.length ? sortClaudeModelsByCost(models) : CLAUDE_MODEL_CATALOG,
    };
  } catch (err) {
    return {
      status: 'unreachable',
      detail: err?.name === 'TimeoutError' ? 'Anthropic timed out.' : (err?.message || 'Could not reach Anthropic.'),
      models: CLAUDE_MODEL_CATALOG,
    };
  }
}

/**
 * Ask Anthropic whether this key works, and list models it may call.
 * Does not log or return the key. Time-bounded so Settings cannot hang.
 * Chat reuses a 1-hour cache so /ai/status is not a live Anthropic round-trip every send.
 *
 * status: none | live | invalid | unreachable | local (W4H_AI_BASE_URL set; see provider.js)
 */
export async function inspectAnthropicKey(apiKey, { force = false } = {}) {
  // Local model server: the models are the ones W4H_AI_MODEL lists; nothing is probed at Anthropic.
  if (isLocalAi()) {
    const models = localModels();
    return models.length
      ? { status: 'local', detail: null, models }
      : { status: 'local', detail: 'W4H_AI_MODEL is empty: name at least one model the local server runs.', models: [] };
  }
  const key = String(apiKey || '').trim();
  if (!key) {
    return { status: 'none', detail: null, models: CLAUDE_MODEL_CATALOG };
  }
  const id = inspectCacheId(key);
  if (!force) {
    const hit = modelInspectCache.get(id);
    if (hit && Date.now() - hit.at < MODEL_LIST_TTL_MS) return hit.value;
    const pending = modelInspectInflight.get(id);
    if (pending) return pending;
  }
  const pending = probeAnthropicKey(key).then((value) => {
    modelInspectCache.set(id, { at: Date.now(), value });
    modelInspectInflight.delete(id);
    return value;
  });
  modelInspectInflight.set(id, pending);
  return pending;
}

/** Models the active Anthropic key may call, plus the platform default if Anthropic omitted it. */
export async function listChatModels(apiKey, extraId) {
  const inspect = await inspectAnthropicKey(apiKey);
  return withPlatformDefault(inspect.models, extraId);
}

export async function isAllowedChatModel(id, apiKey, extraId) {
  const wanted = String(id || '').trim();
  if (!wanted) return false;
  const models = await listChatModels(apiKey, extraId);
  return models.some((m) => m.id === wanted);
}

export async function createClaudeMessage({
  apiKey,
  model,
  system,
  messages,
  maxTokens = 2048,
  effort,
}) {
  const res = await fetch(aiMessagesUrl(), {
    method: 'POST',
    headers: anthropicHeaders(apiKey),
    body: JSON.stringify(withEffort({
      model,
      max_tokens: maxTokens,
      system,
      messages,
    }, effort)),
  });

  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = body?.error?.message || body?.error || res.statusText;
    const err = new Error(`Claude request failed (${res.status}): ${detail}`);
    err.status = res.status >= 400 && res.status < 600 ? res.status : 502;
    throw err;
  }

  const text = Array.isArray(body.content)
    ? body.content.filter((p) => p.type === 'text').map((p) => p.text).join('\n')
    : '';

  return {
    text,
    model: body.model || model,
    usage: {
      input_tokens: body.usage?.input_tokens ?? 0,
      output_tokens: body.usage?.output_tokens ?? 0,
    },
  };
}

/**
 * One agent step (ADR-034): a Messages call with tools. Returns the raw content blocks and
 * stop_reason so the loop can run tool_use blocks. `toolChoice: 'none'` asks for a final answer.
 */
export async function createClaudeTurn({
  apiKey,
  model,
  system,
  messages,
  tools = [],
  toolChoice,
  maxTokens = 4096,
  effort,
  onDelta,
  onThinking,
  onUsage,
  progress,
  signal,
}) {
  const body = withEffort({ model, max_tokens: maxTokens, system, messages }, effort);
  if (tools.length) {
    body.tools = tools;
    if (toolChoice) body.tool_choice = { type: toolChoice };
  }
  body.stream = true;
  const res = await fetch(aiMessagesUrl(), {
    method: 'POST',
    headers: anthropicHeaders(apiKey),
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    throw claudeHttpError(res, await res.json().catch(() => ({})));
  }
  const out = await readClaudeSse(res, { onText: onDelta, onThinking, onUsage, progress });
  return {
    content: out.content,
    stop_reason: out.stop_reason,
    model: out.model || model,
    usage: out.usage,
  };
}

/**
 * Same call as createClaudeMessage, but reads the response as an SSE stream
 * and invokes onDelta(textChunk) as each content_block_delta arrives, so the
 * caller can forward text to a client incrementally instead of waiting for
 * the full reply. Resolves with the same {text, model, usage} shape once the
 * stream ends, for persistence/usage-accounting call sites that need the total.
 */
export async function streamClaudeMessage({
  apiKey,
  model,
  system,
  messages,
  maxTokens = 2048,
  effort,
  onDelta,
  onThinking,
  onUsage,
  signal,
}) {
  const res = await fetch(aiMessagesUrl(), {
    method: 'POST',
    headers: anthropicHeaders(apiKey),
    body: JSON.stringify(withEffort({
      model,
      max_tokens: maxTokens,
      system,
      messages,
      stream: true,
    }, effort)),
    signal,
  });

  if (!res.ok) {
    throw claudeHttpError(res, await res.json().catch(() => ({})));
  }

  const out = await readClaudeSse(res, { onText: onDelta, onThinking, onUsage });
  return {
    text: out.text,
    model: out.model || model,
    usage: out.usage,
  };
}
