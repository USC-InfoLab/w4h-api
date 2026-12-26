import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  aiBaseUrl, aiMessagesUrl, aiProvider, aiServerHost, isLocalAi, localApiKey, localModels,
} from './provider.js';
import { createClaudeMessage, inspectAnthropicKey, listChatModels } from './claude.js';
import { pickAutoModel } from './auto-model.js';

const ENV = ['W4H_AI_BASE_URL', 'W4H_AI_MODEL', 'W4H_AI_API_KEY'];
const saved = Object.fromEntries(ENV.map((k) => [k, process.env[k]]));
const realFetch = globalThis.fetch;

afterEach(() => {
  for (const k of ENV) {
    if (saved[k] === undefined) delete process.env[k];
    else process.env[k] = saved[k];
  }
  globalThis.fetch = realFetch;
});

function useLocal(models = 'qwen3:32b, llama3.3:70b') {
  process.env.W4H_AI_BASE_URL = 'http://host.docker.internal:11434/';
  process.env.W4H_AI_MODEL = models;
  delete process.env.W4H_AI_API_KEY;
}

test('default is Anthropic', () => {
  for (const k of ENV) delete process.env[k];
  assert.equal(aiBaseUrl(), 'https://api.anthropic.com');
  assert.equal(aiMessagesUrl(), 'https://api.anthropic.com/v1/messages');
  assert.equal(isLocalAi(), false);
  assert.equal(aiProvider(), 'anthropic');
  assert.equal(aiServerHost(), null);
});

test('an explicit Anthropic URL is still Anthropic', () => {
  process.env.W4H_AI_BASE_URL = 'https://api.anthropic.com/';
  assert.equal(isLocalAi(), false);
});

test('a local server URL switches to local; trailing slash removed', () => {
  useLocal();
  assert.equal(isLocalAi(), true);
  assert.equal(aiProvider(), 'local');
  assert.equal(aiMessagesUrl(), 'http://host.docker.internal:11434/v1/messages');
  assert.equal(aiServerHost(), 'host.docker.internal:11434');
});

test('local models come from W4H_AI_MODEL, in order', () => {
  useLocal();
  assert.deepEqual(localModels().map((m) => m.id), ['qwen3:32b', 'llama3.3:70b']);
});

test('local key: W4H_AI_API_KEY, else a placeholder', () => {
  useLocal();
  assert.equal(localApiKey(), 'local');
  process.env.W4H_AI_API_KEY = 'sk-local-test';
  assert.equal(localApiKey(), 'sk-local-test');
});

test('local: model list and key check never call Anthropic', async () => {
  useLocal();
  globalThis.fetch = async (url) => { throw new Error(`unexpected fetch ${url}`); };
  const inspect = await inspectAnthropicKey('local', { force: true });
  assert.equal(inspect.status, 'local');
  assert.deepEqual(inspect.models.map((m) => m.id), ['qwen3:32b', 'llama3.3:70b']);
  const models = await listChatModels('local', 'claude-haiku-4-5-20251001');
  assert.deepEqual(models.map((m) => m.id), ['qwen3:32b', 'llama3.3:70b']);
});

test('local with no W4H_AI_MODEL says what is missing', async () => {
  useLocal('');
  const inspect = await inspectAnthropicKey('local', { force: true });
  assert.equal(inspect.models.length, 0);
  assert.match(inspect.detail, /W4H_AI_MODEL/);
});

test('local: messages go to the local server, without effort', async () => {
  useLocal();
  let seen;
  globalThis.fetch = async (url, init) => {
    seen = { url, headers: init.headers, body: JSON.parse(init.body) };
    return new Response(JSON.stringify({
      model: 'qwen3:32b', content: [{ type: 'text', text: 'ok' }], usage: { input_tokens: 3, output_tokens: 1 },
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  const out = await createClaudeMessage({
    apiKey: 'local', model: 'qwen3:32b', system: 's', messages: [{ role: 'user', content: 'hi' }], effort: 'high',
  });
  assert.equal(seen.url, 'http://host.docker.internal:11434/v1/messages');
  assert.equal(seen.body.output_config, undefined);
  assert.equal(seen.headers.authorization, 'Bearer local');
  assert.equal(out.text, 'ok');
});

test('Anthropic: effort is sent and there is no bearer header', async () => {
  for (const k of ENV) delete process.env[k];
  let seen;
  globalThis.fetch = async (url, init) => {
    seen = { url, headers: init.headers, body: JSON.parse(init.body) };
    return new Response(JSON.stringify({ content: [], usage: {} }), { status: 200 });
  };
  await createClaudeMessage({
    apiKey: 'k', model: 'claude-sonnet-5-5', system: 's', messages: [], effort: 'high',
  });
  assert.equal(seen.url, 'https://api.anthropic.com/v1/messages');
  assert.deepEqual(seen.body.output_config, { effort: 'high' });
  assert.equal(seen.headers.authorization, undefined);
});

test('Auto with one local model picks it', () => {
  useLocal('qwen3:32b');
  const picked = pickAutoModel({
    models: localModels(), defaultModel: 'qwen3:32b', messages: [{ role: 'user', content: 'Draft SQL for steps' }],
  });
  assert.equal(picked.model, 'qwen3:32b');
});
