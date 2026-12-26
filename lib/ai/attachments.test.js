import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readDumpProfiles, dumpProfileText } from './attachments.js';
import { reviewPhi } from './phi.js';

const big = {
  name: '*-CREA-*-AccelerometerComp.csv',
  path: 'Study/ActivPAL Free Living Data/*/*-CREA-*-AccelerometerComp.csv',
  bytes: 3712345678,
  delimiter: 'comma',
  headers: ['Time', 'X', 'Y', 'Z'],
  column_kinds: ['excel_serial', 'integer', 'integer', 'integer'],
  approx_rows: 1234567890,
  looks_like: 'activpal_accelerometer_comp',
  file_count: 16,
};

test('sizes and row counts of a large group are not flagged as identifiers', () => {
  const { profiles } = readDumpProfiles([big]);
  const phi = reviewPhi([{ role: 'user', content: 'Draft an importer.' }], profiles.map((p) => ({ name: p.name, text: dumpProfileText(p) })));
  assert.equal(phi.clear.length, 0);
  assert.equal((phi.unclear || []).length, 0);
});

test('a long number in a header is still flagged', () => {
  const { profiles } = readDumpProfiles([{ ...big, headers: ['Time', '123456789012'] }]);
  const phi = reviewPhi([{ role: 'user', content: 'Draft an importer.' }], profiles.map((p) => ({ name: p.name, text: dumpProfileText(p) })));
  assert.ok(phi.clear.length + (phi.unclear || []).length > 0);
});
