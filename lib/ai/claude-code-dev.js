/**
 * Dev-only chat provider: route PHI-safe AI chat through the Claude Agent SDK
 * (Claude Code as a library) so local development uses the developer's own
 * Claude Code sign-in (claude.ai Pro/Max subscription) instead of API tokens.
 *
 * Enable with AI_DEV_PROVIDER=claude-code in .env. Ignored when
 * NODE_ENV=production (same guard as DEV_LOGIN_AS). Never offer this to other
 * users: a personal subscription is for the developer's own use only.
 *
 * Same contract as createClaudeMessage / streamClaudeMessage in claude.js:
 * resolves { text, model, usage }. The SDK is a devDependency and is imported
 * lazily, so production installs (npm install --omit=dev) never load it.
 */

import { toolInputProgress } from './tool-progress.js';
import { AGENT_INSTRUCTIONS, MAX_STEPS } from './agent.js';
import { executeTool, toolsFor } from './tools.js';

export const DEV_BILLING_SOURCE = 'claude_code_dev';

export function claudeCodeDevEnabled() {
  return process.env.NODE_ENV !== 'production'
    && String(process.env.AI_DEV_PROVIDER || '').trim().toLowerCase() === 'claude-code';
}

/** Model passed to Claude Code; unset uses Claude Code's own default. Aliases like `sonnet` work. */
function devModel() {
  return String(process.env.AI_DEV_MODEL || '').trim() || undefined;
}

/**
 * Env for the Claude Code subprocess. API-key variables are removed so Claude
 * Code falls back to the developer's interactive sign-in instead of billing a key.
 */
function subprocessEnv() {
  const env = { ...process.env, CLAUDE_AGENT_SDK_CLIENT_APP: 'w4h-api-dev' };
  delete env.ANTHROPIC_API_KEY;
  delete env.ANTHROPIC_AUTH_TOKEN;
  return env;
}

/**
 * The SDK takes one prompt, so earlier turns are rendered into it. The W4H system
 * prompt stays the system prompt (it replaces Claude Code's own prompt).
 */
function renderPrompt(messages) {
  const turns = messages.filter((m) => m.role === 'user' || m.role === 'assistant');
  const last = turns[turns.length - 1];
  const history = turns.slice(0, -1);
  if (!history.length) return String(last?.content ?? '');
  const lines = history.map((m) => `<${m.role}>\n${m.content}\n</${m.role}>`);
  return `Conversation so far:\n${lines.join('\n')}\n\nReply to the latest user message:\n${last?.content ?? ''}`;
}

async function loadSdk() {
  try {
    return await import('@anthropic-ai/claude-agent-sdk');
  } catch {
    const err = new Error('AI_DEV_PROVIDER=claude-code needs the dev dependency: npm install (without --omit=dev).');
    err.status = 503;
    throw err;
  }
}

async function runQuery({ system, messages, onDelta, signal }) {
  const sdk = await loadSdk();

  const abortController = new AbortController();
  if (signal) {
    if (signal.aborted) abortController.abort();
    else signal.addEventListener('abort', () => abortController.abort(), { once: true });
  }

  const q = sdk.query({
    prompt: renderPrompt(messages),
    options: {
      systemPrompt: system,
      model: devModel(),
      tools: [], // plain chat: no file, shell or web tools
      settingSources: [], // ignore ~/.claude and project settings / CLAUDE.md
      maxTurns: 1,
      persistSession: false,
      includePartialMessages: true,
      abortController,
      env: subprocessEnv(),
    },
  });

  let streamed = '';
  let assistantText = '';
  let modelOut = devModel() || 'claude-code';
  for await (const msg of q) {
    if (msg.type === 'system' && msg.subtype === 'init') {
      if (msg.model) modelOut = msg.model;
      if (msg.apiKeySource && msg.apiKeySource !== 'none') {
        console.warn(`[ai dev] Claude Code is using an API key (${msg.apiKeySource}); run \`claude\` and /login with your subscription to avoid API charges.`);
      }
    } else if (msg.type === 'stream_event') {
      const evt = msg.event;
      if (evt?.type === 'content_block_delta' && evt.delta?.type === 'text_delta') {
        streamed += evt.delta.text;
        onDelta?.(evt.delta.text);
      }
    } else if (msg.type === 'assistant') {
      if (msg.message?.model) modelOut = msg.message.model;
      const parts = Array.isArray(msg.message?.content) ? msg.message.content : [];
      assistantText += parts.filter((p) => p.type === 'text').map((p) => p.text).join('');
    } else if (msg.type === 'result') {
      if (msg.subtype !== 'success' || msg.is_error) {
        const err = new Error(`Claude Code (dev) failed: ${msg.subtype}${msg.result ? ` — ${msg.result}` : ''}`);
        err.status = 502;
        throw err;
      }
      return {
        text: msg.result || assistantText || streamed,
        model: `${modelOut} (claude-code dev)`,
        usage: {
          input_tokens: msg.usage?.input_tokens ?? 0,
          output_tokens: msg.usage?.output_tokens ?? 0,
        },
      };
    }
  }
  const err = new Error('Claude Code (dev) ended without a result. Is Claude Code signed in? Run `claude` then /login.');
  err.status = 502;
  throw err;
}

/**
 * Agent mode on the dev path (ADR-034 §1). Claude Code runs the tool loop; each W4H tool is an
 * in-process MCP tool whose handler calls the same executeTool as the API path, so tools run as
 * the user with the same access checks, and outputs pass the same identifier check before the
 * model sees them. Claude Code's own tools (files, shell, web) stay off, and anything that is
 * not a W4H tool is denied. Same result shape as runAgent: { text, model, usage, steps, artifacts }.
 */
export async function runClaudeCodeDevAgent({
  system, messages, ctx, onEvent = () => {}, onDelta, onThinking, signal, maxSteps = MAX_STEPS,
}) {
  const sdk = await loadSdk();
  const { z } = await import('zod');
  const defs = toolsFor(ctx);
  const steps = [];
  const artifacts = [];
  let calls = 0;

  const shapeOf = (schema) => {
    try {
      return z.fromJSONSchema(schema || { type: 'object', properties: {} }).shape || {};
    } catch {
      const req = new Set(schema?.required || []);
      return Object.fromEntries(Object.keys(schema?.properties || {})
        .map((k) => [k, req.has(k) ? z.any() : z.any().optional()]));
    }
  };

  const mcpTools = defs.map((t) => sdk.tool(t.name, t.description, shapeOf(t.input_schema), async (args) => {
    calls += 1;
    if (calls > maxSteps) {
      return {
        content: [{ type: 'text', text: JSON.stringify({ error: 'The tool step limit is reached: answer now with what you have.' }) }],
        isError: true,
      };
    }
    const id = `dev_${calls}`;
    onEvent({ type: 'tool_start', id, name: t.name });
    const out = await executeTool(t.name, args, ctx);
    const record = { id, name: t.name, ok: out.ok, summary: out.summary, ms: out.ms, class: out.class || null };
    steps.push(record);
    if (out.ui) artifacts.push({ ...out.ui, tool: t.name, step_id: id });
    onEvent({ type: 'tool_end', ...record, ui: out.ui || null });
    const text = out.modelText ?? JSON.stringify({ error: out.summary || 'The tool failed.' });
    return { content: [{ type: 'text', text }], ...(out.ok ? {} : { isError: true }) };
  }));

  const server = sdk.createSdkMcpServer({ name: 'w4h', version: '1.0.0', tools: mcpTools });
  const allowed = defs.map((t) => `mcp__w4h__${t.name}`);
  const abortController = new AbortController();
  if (signal) {
    if (signal.aborted) abortController.abort();
    else signal.addEventListener('abort', () => abortController.abort(), { once: true });
  }

  const q = sdk.query({
    prompt: renderPrompt(messages),
    options: {
      systemPrompt: `${system}\n${AGENT_INSTRUCTIONS}\nHere the tools are named mcp__w4h__<tool>; use them exactly as the tool names above.`,
      model: devModel(),
      tools: [], // no Claude Code built-ins: only the W4H tools below
      mcpServers: { w4h: server },
      // tools: [] removes Claude Code's built-ins, so only these W4H tools exist; no canUseTool
      // (the SDK ignores it for tools listed here and warns).
      allowedTools: allowed,
      settingSources: [],
      maxTurns: maxSteps + 2,
      persistSession: false,
      includePartialMessages: !!onDelta,
      // The SDK's default thinking display sends empty thinking text; ask for the
      // summary so the chat shows what the model is working on during long turns.
      ...(onThinking ? { thinking: { type: 'adaptive', display: 'summarized' } } : {}),
      abortController,
      env: subprocessEnv(),
    },
  });

  let modelOut = devModel() || 'claude-code';
  let assistantText = '';
  const progress = toolInputProgress(onEvent);
  for await (const msg of q) {
    if (msg.type === 'system' && msg.subtype === 'init') {
      if (msg.model) modelOut = msg.model;
    } else if (msg.type === 'stream_event') {
      // Progress while nothing shows yet: thinking, and tool inputs being written
      // (a spec.yaml or a notebook can take a minute before the tool runs).
      const evt = msg.event;
      if (evt?.type === 'content_block_start') {
        const b = evt.content_block || {};
        if (b.type === 'thinking') progress.thinking();
        if (b.type === 'tool_use') progress.start(b.name);
      } else if (evt?.type === 'content_block_delta') {
        const d = evt.delta || {};
        if (d.type === 'text_delta') onDelta?.(d.text);
        else if (d.type === 'thinking_delta') onThinking?.(d.thinking);
        else if (d.type === 'input_json_delta') progress.delta(d.partial_json);
      } else if (evt?.type === 'content_block_stop') {
        progress.stop();
      }
    } else if (msg.type === 'assistant') {
      if (msg.message?.model) modelOut = msg.message.model;
      const parts = Array.isArray(msg.message?.content) ? msg.message.content : [];
      const text = parts.filter((p) => p.type === 'text').map((p) => p.text).join('');
      if (text) assistantText = text;
    } else if (msg.type === 'result') {
      if (msg.subtype !== 'success' || msg.is_error) {
        // Hitting maxTurns still returns what the tools found; other failures are errors.
        if (msg.subtype !== 'error_max_turns') {
          const err = new Error(`Claude Code (dev) failed: ${msg.subtype}${msg.result ? ` — ${msg.result}` : ''}`);
          err.status = 502;
          throw err;
        }
      }
      return {
        text: msg.result || assistantText,
        model: `${modelOut} (claude-code dev)`,
        usage: { input_tokens: msg.usage?.input_tokens ?? 0, output_tokens: msg.usage?.output_tokens ?? 0 },
        steps,
        artifacts,
      };
    }
  }
  const err = new Error('Claude Code (dev) ended without a result. Is Claude Code signed in? Run `claude` then /login.');
  err.status = 502;
  throw err;
}

export function createClaudeCodeDevMessage({ system, messages }) {
  return runQuery({ system, messages });
}

export function streamClaudeCodeDevMessage({ system, messages, onDelta, signal }) {
  return runQuery({ system, messages, onDelta, signal });
}

/**
 * Apply dev mode to an authorizeAiCall result. Team membership, disabled-AI and
 * platform-disabled denials still apply; only "no key / no team / quota" denials
 * are lifted, and allowed calls are re-labelled so they never count against quota.
 */
export function applyClaudeCodeDevAuth(auth) {
  if (!claudeCodeDevEnabled()) return auth;
  const liftable = auth.allowed || auth.empty || auth.status === 429;
  if (!liftable) return auth;
  return {
    ...auth,
    allowed: true,
    status: undefined,
    error: undefined,
    empty: false,
    apiKey: null,
    billingSource: DEV_BILLING_SOURCE,
    keyScope: 'claude_code_dev',
    model: devModel() || 'claude-code default',
  };
}
