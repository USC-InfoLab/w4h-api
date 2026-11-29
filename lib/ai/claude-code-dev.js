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

async function runQuery({ system, messages, onDelta, signal }) {
  let sdk;
  try {
    sdk = await import('@anthropic-ai/claude-agent-sdk');
  } catch {
    const err = new Error('AI_DEV_PROVIDER=claude-code needs the dev dependency: npm install (without --omit=dev).');
    err.status = 503;
    throw err;
  }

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
      includePartialMessages: !!onDelta,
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
