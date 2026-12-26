import { test } from 'node:test';
import assert from 'node:assert/strict';
import { redactPhi, reviewPhi, scanPhiText } from './phi.js';

const user = (content) => ({ role: 'user', content });
const assistant = (content) => ({ role: 'assistant', content });
const reasons = (findings) => [...new Set(findings.map((f) => f.reason))].sort();
const review = (text) => reviewPhi([user(text)]);

// ---------------------------------------------------------------------------
// Clear identifiers: blocked, nobody can send them.
// ---------------------------------------------------------------------------

test('clear: each identifier type is caught', () => {
  const cases = {
    email: 'Contact jane.doe@example.org about the dataset',
    ssn: 'Her SSN is 123-45-6789',
    mrn: 'MRN: 00123456 had a gap',
    subject_id: 'Look at subject_id: A001 please',
    gps: 'She was at 34.02234, -118.28512 at noon',
  };
  for (const [reason, text] of Object.entries(cases)) {
    const { clear } = review(text);
    assert.ok(clear.some((f) => f.reason === reason), `${reason} not caught in: ${text}`);
  }
});

test('clear: identifier variants', () => {
  assert.equal(review('medical record #AB-12345').clear[0]?.reason, 'mrn');
  assert.equal(review('participant id = P-0042').clear[0]?.reason, 'subject_id');
  assert.equal(review('Patient identifier: 9917').clear[0]?.reason, 'subject_id');
  assert.equal(review('-33.86882,151.20929').clear[0]?.reason, 'gps');
  assert.equal(review('Mail ME@USC.EDU').clear[0]?.reason, 'email');
});

test('clear: ordinary research text passes', () => {
  const ok = [
    'How many participants are in this dataset?',
    'Compute METs per day for the Fitbit sample',
    'What is the mean heart rate between 2024-01-01 and 2024-03-31?',
    'Show the medical record linkage options', // no ID after the words
    'Use a 60 s epoch and 34.02 as threshold', // too few decimals for coordinates
    'Subject count is 12',
    'Version 1.2.3, cadence 1.5 Hz',
  ];
  for (const text of ok) assert.deepEqual(review(text).clear, [], text);
});

test('clear: MRN needs a digit, so a plain word after "MRN" passes', () => {
  assert.deepEqual(review('MRN: unknown').clear, []);
});

test('clear: SSN needs the dashed shape; a date does not match', () => {
  assert.deepEqual(review('Started 2024-01-15').clear.filter((f) => f.reason === 'ssn'), []);
});

test('clear: GPS needs a pair with 4+ decimals; a single coordinate passes as clear', () => {
  assert.deepEqual(review('latitude band 34.0223').clear, []);
});

// ---------------------------------------------------------------------------
// Unclear: shown to the user, who edits or confirms.
// ---------------------------------------------------------------------------

test('unclear: long numbers, raw data and lat/lon wording are flagged', () => {
  assert.deepEqual(reasons(review('Account 123456789').unclear), ['long_identifier']);
  assert.deepEqual(reasons(review('Send me the raw rows').unclear), ['raw_signal_or_location']);
  assert.deepEqual(reasons(review('the GPS track for Monday').unclear), ['raw_signal_or_location']);
  assert.deepEqual(reasons(review('lat: 34').unclear), ['raw_signal_or_location']);
  assert.deepEqual(reasons(review('longitude= -118').unclear), ['raw_signal_or_location']);
});

test('unclear: UUIDs (W4H ids) are not long identifiers', () => {
  const { clear, unclear } = review('Dataset 3f2b1c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d has 12 subjects');
  assert.deepEqual(clear, []);
  assert.deepEqual(unclear, []);
});

test('unclear: eight digits pass, nine are flagged', () => {
  assert.deepEqual(review('rows 12345678').unclear, []);
  assert.equal(review('rows 123456789').unclear.length, 1);
});

// ---------------------------------------------------------------------------
// Which turns and files are checked.
// ---------------------------------------------------------------------------

test('history: clear identifiers in earlier user turns still block', () => {
  const { clear } = reviewPhi([
    user('my email is a@b.org'),
    assistant('Thanks.'),
    user('Now compute METs'),
  ]);
  assert.equal(clear.length, 1);
  assert.equal(clear[0].where, 'an earlier message');
});

test('history: unclear findings come from the new message only', () => {
  const { unclear } = reviewPhi([
    user('the raw rows please'),
    assistant('I cannot see rows.'),
    user('Then a daily mean'),
  ]);
  assert.deepEqual(unclear, []);
});

test('history: assistant turns are not checked', () => {
  const { clear, unclear } = reviewPhi([
    user('Give an example email'),
    assistant('For example jane@example.org'),
    user('ok'),
  ]);
  assert.deepEqual(clear, []);
  assert.deepEqual(unclear, []);
});

test('files: name and text are checked at both levels', () => {
  const { clear, unclear } = reviewPhi([user('see file')], [
    { name: 'notes.txt', text: 'id,ssn\n1,123-45-6789' },
    { name: 'export-123456789.csv', text: 'time,hr' },
  ]);
  assert.deepEqual(reasons(clear), ['ssn']);
  assert.equal(clear[0].where, 'notes.txt');
  assert.deepEqual(reasons(unclear), ['long_identifier']);
  assert.equal(unclear[0].where, 'export-123456789.csv');
});

test('findings: match text is cut to 80 characters and at most 3 per rule', () => {
  const many = Array.from({ length: 6 }, (_, i) => `u${i}@example.org`).join(' ');
  const { clear } = review(many);
  assert.equal(clear.length, 3);
  const long = `${'a'.repeat(100)}@example.org`;
  assert.ok(review(long).clear[0].match.length <= 80);
});

// ---------------------------------------------------------------------------
// scanPhiText (names dropped when suspicious) and redactPhi (replayed replies,
// agent tool results: any change means the result is withheld from the model).
// ---------------------------------------------------------------------------

test('scanPhiText: either level blocks a name', () => {
  assert.deepEqual(scanPhiText('Sleep study 2025'), { blocked: false, reasons: [] });
  assert.equal(scanPhiText('PI jane@usc.edu project').blocked, true);
  assert.equal(scanPhiText('Cohort 123456789').blocked, true);
  assert.equal(scanPhiText(null).blocked, false);
});

test('redactPhi: replaces clear identifiers and leaves the rest', () => {
  assert.equal(
    redactPhi('Write to jane@example.org or call about 123-45-6789.'),
    'Write to [email removed] or call about [ssn removed].',
  );
  assert.equal(redactPhi('Mean HR 72.4 over 12 subjects'), 'Mean HR 72.4 over 12 subjects');
  assert.equal(redactPhi(undefined), '');
});

test('redactPhi: a tool result with a subject id or coordinates changes (so it is withheld)', () => {
  const toolResult = (model) => JSON.stringify(model);
  const safe = toolResult({ columns: ['day', 'mean_hr'], row_count: 30, numeric_summary: { mean_hr: { n: 30, mean: 71.2, min: 58, max: 96 } } });
  assert.equal(redactPhi(safe), safe);
  for (const leak of [
    { note: 'subject_id: A001 has the most rows' },
    { last_fix: '34.02234,-118.28512' },
    { owner: 'pi@usc.edu' },
  ]) {
    const t = toolResult(leak);
    assert.notEqual(redactPhi(t), t, JSON.stringify(leak));
  }
});

test('redactPhi: unclear patterns are left in replayed replies', () => {
  // Only clear identifiers are removed; long numbers in a reply do not block the conversation.
  assert.equal(redactPhi('Row count 123456789'), 'Row count 123456789');
});

// ---------------------------------------------------------------------------
// Known limits, pinned so a change in behavior is noticed. The filter is a backstop:
// the model never receives rows. See w4h-docs/dev/pilot-security-questions.md §1.
// ---------------------------------------------------------------------------

test('known limit: names and short study ids are not recognized', () => {
  assert.deepEqual(review('Jane Doe, born March 3 1961, wore the device').clear, []);
  assert.deepEqual(review('Check A001 and A002').clear, []);
});

test('known limit: a long number joined by "_" or letters is not a long identifier', () => {
  // \b does not split on "_", so file names like export_123456789.csv are not flagged.
  assert.deepEqual(review('export_123456789.csv').unclear, []);
});
