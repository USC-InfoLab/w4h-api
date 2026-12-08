import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pickAutoModel } from './auto-model.js';

const models = [
  { id: 'claude-opus-5-5' }, { id: 'claude-sonnet-5-5' }, { id: 'claude-haiku-5-5' },
];
const ask = (content, extra = {}) => pickAutoModel({
  models, defaultModel: 'claude-sonnet-5-5', messages: [{ role: 'user', content }], ...extra,
});

test('short Ask question → cheapest model', () => {
  assert.deepEqual(ask('What is a GeoMTS table?', { agent: false }), { model: 'claude-haiku-5-5', reason: 'short_question' });
});

test('Agent question → lab default', () => {
  assert.deepEqual(ask('How many participants are in this dataset?'), { model: 'claude-sonnet-5-5', reason: 'default' });
});

test('files, drafting or a long conversation → most capable', () => {
  assert.equal(ask('look at this', { profiles: 1, agent: false }).model, 'claude-opus-5-5');
  assert.equal(ask('Draft an importer for these files').reason, 'drafting_or_analysis');
  const long = Array.from({ length: 13 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'x' }));
  assert.equal(pickAutoModel({ models, defaultModel: 'claude-sonnet-5-5', messages: long }).reason, 'long_conversation');
});

test('missing families and default fall back sensibly', () => {
  const only = [{ id: 'claude-sonnet-5-5' }];
  assert.equal(pickAutoModel({ models: only, defaultModel: 'gone', agent: false, messages: [{ role: 'user', content: 'hi' }] }).model, 'claude-sonnet-5-5');
  assert.deepEqual(pickAutoModel({ models: [], defaultModel: 'claude-sonnet-5-5' }), { model: 'claude-sonnet-5-5', reason: 'default' });
});
