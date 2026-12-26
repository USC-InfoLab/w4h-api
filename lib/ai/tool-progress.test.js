import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toolInputProgress } from './tool-progress.js';

test('a file being written is reported by path and size', () => {
  const events = [];
  const p = toolInputProgress((e) => events.push(e.text), { throttleMs: 0 });
  p.thinking();
  p.start('mcp__w4h__write_module_file');
  p.delta('{"pa');
  p.delta('th": "fixtures/SUBJ1/a.csv", "content": "');
  p.delta('x'.repeat(2048));
  p.stop();
  p.delta('ignored after stop');
  assert.deepEqual(events.slice(0, 3), ['Thinking', 'Preparing write_module_file', 'Preparing write_module_file · 0.0 KB']);
  assert.match(events.at(-1), /^Writing fixtures\/SUBJ1\/a\.csv · 2\.\d KB$/);
  assert.equal(events.length, 5);
});
