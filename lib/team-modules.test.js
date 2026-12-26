import { test } from 'node:test';
import assert from 'node:assert/strict';
import { inspectModuleFiles, normalizeModuleKind } from './team-modules.js';

test('a draft with spec.yaml is an import spec (ADR-041)', () => {
  const out = inspectModuleFiles({
    'spec.yaml': 'spec: 1\nname: demo\nkinds:\n  - id: daily\n    match: ["*.csv"]\n',
    'fixtures/a.csv': 'Date,Steps\n45000,1\n',
  });
  assert.equal(out.kind, 'import_spec');
  assert.equal(out.spec.name, 'demo');
});

test('spec.yaml without spec: 1 or kinds is refused', () => {
  assert.throws(() => inspectModuleFiles({ 'spec.yaml': 'name: x\nkinds: []\n' }), /spec: 1/);
  assert.throws(() => inspectModuleFiles({ 'spec.yaml': 'spec: 1\nname: x\n' }), /kinds/);
});

test('import_spec is an accepted kind', () => {
  assert.equal(normalizeModuleKind('import_spec'), 'import_spec');
});

test('repository address is normalised and checked (ADR-037 A1)', async () => {
  const { normalizeRepoUrl, normalizeRepoTag } = await import('./team-modules.js');
  assert.equal(normalizeRepoUrl('https://GitHub.com/lab/activpal-importer.git/'), 'https://github.com/lab/activpal-importer');
  assert.equal(normalizeRepoUrl('https://github.com/lab/repo/tree/main'), 'https://github.com/lab/repo');
  assert.throws(() => normalizeRepoUrl('git@github.com:lab/repo.git'));
  assert.throws(() => normalizeRepoUrl('http://github.com/lab/repo'));
  assert.throws(() => normalizeRepoUrl('https://user:tok@github.com/lab/repo'));
  assert.throws(() => normalizeRepoUrl('https://github.com/lab'));
  assert.equal(normalizeRepoTag(''), null);
  assert.equal(normalizeRepoTag('v0.1.0'), 'v0.1.0');
  assert.throws(() => normalizeRepoTag('0.1'));
});

test('public check asks GitHub only about github.com addresses', async () => {
  const { isPublicRepo } = await import('./team-modules.js');
  const seen = [];
  const fake = (body, status = 200) => async (url) => {
    seen.push(url);
    return { status, ok: status < 400, json: async () => body };
  };
  assert.equal(await isPublicRepo('https://github.com/lab/repo', fake({ private: false })), true);
  assert.equal(await isPublicRepo('https://github.com/lab/repo', fake({}, 404)), false);
  assert.equal(await isPublicRepo('https://github.com/lab/repo', fake({}, 403)), null);
  assert.equal(await isPublicRepo('https://gitlab.com/lab/repo', fake({ private: false })), null);
  assert.deepEqual(seen, Array(3).fill('https://api.github.com/repos/lab/repo'));
});
