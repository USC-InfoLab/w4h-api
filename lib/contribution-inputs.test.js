import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import os from 'os';
import path from 'path';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w4h-inputs-'));
process.env.CONTRIBUTION_RUNNER_REPO_ROOT = root;
const { fileInputForSlug, resolveRunOptions, runOptionsEnv, runOptionsForSlug } = await import('./contribution-inputs.js');

fs.mkdirSync(path.join(root, 'demo-importer'));
fs.writeFileSync(path.join(root, 'demo-importer', 'contribution.yaml'), `
inputs:
  - key: files
    type: files
options:
  - key: raw_accelerometer
    type: boolean
    label: Accelerometer at full resolution
    help: Every sample, in g.
    requires: "*.avro"
    rows_per_file: 115200
  - key: Bad-Key
    label: refused (key)
  - key: no_label
  - key: pick_one
    type: choice
    label: refused (type)
  - key: on_by_default
    label: Already on
    default: true
`);

test('options are read from contribution.yaml, invalid declarations dropped', () => {
  const opts = runOptionsForSlug('demo-importer');
  assert.deepEqual(opts.map((o) => o.key), ['raw_accelerometer', 'on_by_default']);
  assert.deepEqual(opts[0], {
    key: 'raw_accelerometer', type: 'boolean', default: false, label: 'Accelerometer at full resolution',
    help: 'Every sample, in g.', requires: '*.avro', rows_per_file: 115200,
  });
  assert.deepEqual(fileInputForSlug('demo-importer').options.map((o) => o.key), ['raw_accelerometer', 'on_by_default']);
  assert.deepEqual(runOptionsForSlug('missing'), []);
  assert.deepEqual(runOptionsForSlug('../etc'), []);
});

test('run options: defaults, overrides, refusals', () => {
  const declared = runOptionsForSlug('demo-importer');
  assert.deepEqual(resolveRunOptions(declared, null).values, { raw_accelerometer: false, on_by_default: true });
  assert.deepEqual(
    resolveRunOptions(declared, { raw_accelerometer: true, on_by_default: false }).values,
    { raw_accelerometer: true, on_by_default: false }
  );
  assert.equal(resolveRunOptions(declared, { raw_gyroscope: true }).ok, false);
  assert.equal(resolveRunOptions(declared, { raw_accelerometer: 'yes' }).ok, false);
  assert.equal(resolveRunOptions(declared, ['raw_accelerometer']).ok, false);
  assert.equal(resolveRunOptions([], { anything: true }).ok, false);
  assert.deepEqual(resolveRunOptions([], undefined), { ok: true, values: {} });
});

test('run options become W4H_OPTION_ env vars', () => {
  assert.deepEqual(runOptionsEnv({ raw_accelerometer: true, raw_bvp: false }), {
    W4H_OPTION_RAW_ACCELEROMETER: '1', W4H_OPTION_RAW_BVP: '0',
  });
});
