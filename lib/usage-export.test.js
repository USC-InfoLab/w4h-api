import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ROW_KEYS, pseudonym, pseudonymKey, safeRoute, scrubRow, toCsv, clampDays, clampWindowEnd } from './usage-export.js';

const SECRET = 'test-token-secret';
const INSTALL_A = pseudonymKey(SECRET, '11111111-1111-4111-8111-111111111111');
const INSTALL_B = pseudonymKey(SECRET, '22222222-2222-4222-8222-222222222222');
const INSTALL_ID_A = '11111111-1111-4111-8111-111111111111';

test('pseudonym is stable per install and differs across installs', () => {
  assert.equal(pseudonym(INSTALL_A, 7), pseudonym(INSTALL_A, 7));
  assert.notEqual(pseudonym(INSTALL_A, 7), pseudonym(INSTALL_A, 8));
  assert.notEqual(pseudonym(INSTALL_A, 7), pseudonym(INSTALL_B, 7));
  assert.match(pseudonym(INSTALL_A, 7), /^[0-9a-f]{16}$/);
  assert.equal(pseudonym(INSTALL_A, null), null);
});

test('pseudonym cannot be recomputed from the published install_id alone', () => {
  const naive = (uid) => pseudonym(Buffer.from(INSTALL_ID_A), uid);
  assert.notEqual(pseudonym(INSTALL_A, 7), naive(7));
  assert.throws(() => pseudonymKey('', INSTALL_ID_A));
});

test('safeRoute keeps templates and drops emails, digit and UUID segments', () => {
  assert.equal(safeRoute('/datasets/:id/import/csv-batch'), '/datasets/:id/import/csv-batch');
  assert.equal(safeRoute('/datasets/42/import/csv-batch'), null);
  assert.equal(safeRoute('/teams/3f2b6a10-1c2d-4e5f-8a9b-0c1d2e3f4a5b'), null);
  assert.equal(safeRoute('/users/user/a@b.org'), null);
  assert.equal(safeRoute(undefined), null);
});

test('scrubRow keeps only the allow-listed keys and no identifying values', () => {
  const raw = {
    user_id: 5,
    team_role: 'team_admin',
    event_type: 'api.request',
    timestamp: new Date('2026-11-20T10:00:00Z'),
    duration_ms: 123,
    metadata: {
      method: 'POST', route: '/datasets/:id/import/csv-batch', status: 200, row_count: 500,
      path: '/datasets/42/import/csv-batch', auth_method: 'api_key', email: 'p@x.org',
      subject: 'secret', page_url: 'http://127.0.0.1:5180/projects/9', team_id: 'abc',
    },
  };
  const row = scrubRow(raw, INSTALL_A);
  assert.deepEqual(Object.keys(row), ROW_KEYS);
  assert.equal(row.route, '/datasets/:id/import/csv-batch');
  assert.equal(row.row_count, 500);
  assert.equal(row.timestamp, '2026-11-20T10:00:00.000Z');
  const flat = JSON.stringify(row);
  assert.ok(!flat.includes('@'), 'no emails');
  assert.ok(!/\/\d+(\/|"|$)/.test(flat), 'no digits-only path segments');
  assert.ok(!flat.includes('secret'));

  // Legacy API-key row with a raw path only: route is null, path is dropped.
  const legacy = scrubRow({ ...raw, metadata: { method: 'GET', path: '/datasets/42', status: 200 } }, INSTALL_A);
  assert.equal(legacy.route, null);
  assert.ok(!JSON.stringify(legacy).includes('42'));
});

test('scrubRow keeps run telemetry fields and drops identifiers and invalid enums', () => {
  const raw = {
    user_id: 5,
    event_type: 'contribution.run.failed',
    timestamp: new Date('2026-11-20T10:00:00Z'),
    duration_ms: 500,
    metadata: {
      route: '/contributions/:slug/run', row_count: 1381051, rows_skipped: 19, signals: 4, signals_planned: 4,
      files: 2, bytes: 3000, mode: 'append', runner: 'local', exit_code: 3, failure: 'importer_exit',
      slug: 'w4h-sample-fitbit-csv-importer', dataset_id: 'ds-secret-id', name: 'Pilot cohort',
    },
  };
  const row = scrubRow(raw, INSTALL_A);
  assert.deepEqual(Object.keys(row), ROW_KEYS);
  assert.deepEqual(
    [row.row_count, row.rows_skipped, row.signals, row.signals_planned, row.files, row.bytes, row.exit_code],
    [1381051, 19, 4, 4, 2, 3000, 3]
  );
  assert.deepEqual([row.mode, row.runner, row.failure], ['append', 'local', 'importer_exit']);
  const flat = JSON.stringify(row);
  for (const leaked of ['fitbit', 'ds-secret-id', 'Pilot']) assert.ok(!flat.includes(leaked), leaked);
  const csv = toCsv({}, [row]);
  assert.ok(csv.includes(',append,local,3,importer_exit'), csv);

  const bad = scrubRow({ ...raw, metadata: { failure: 'Traceback /home/p', mode: 'APPEND', runner: 'x'.repeat(33) } }, INSTALL_A);
  assert.deepEqual([bad.failure, bad.mode, bad.runner], [null, null, null]);
  // per-field allow-lists, not a shape check
  const unknown = scrubRow({ ...raw, metadata: { failure: 'bogus', mode: 'help', runner: 'cloud' } }, INSTALL_A);
  assert.deepEqual([unknown.failure, unknown.mode, unknown.runner], [null, null, null]);
  for (const mode of ['append', 'replace', 'preview', 'write_back']) {
    assert.equal(scrubRow({ ...raw, metadata: { mode } }, INSTALL_A).mode, mode);
  }
});

test('scrubRow leaves the run columns null for events that are not runs', () => {
  const RUN_COLUMNS = ['rows_skipped', 'signals', 'signals_planned', 'files', 'bytes', 'mode', 'runner', 'exit_code', 'failure'];
  for (const metadata of [
    { mode: 'help', route: '/ai/chat' },
    { mode: 'append', runner: 'local', exit_code: 3, files: 2, bytes: 10, signals: 1, failure: 'sql_error' },
  ]) {
    const row = scrubRow({ user_id: 5, event_type: 'ai.chat', timestamp: new Date(), metadata }, INSTALL_A);
    assert.deepEqual(RUN_COLUMNS.map((k) => row[k]), RUN_COLUMNS.map(() => null), JSON.stringify(metadata));
  }
});

test('toCsv writes header then quoted cells (no # preamble)', () => {
  const csv = toCsv({ install_id: INSTALL_ID_A, row_count: 1 }, [
    { pseudonym: 'abc', event_type: 'page.view', timestamp: 't', route: '/a,b' },
  ]);
  const lines = csv.trim().split('\n');
  assert.equal(lines[0], ROW_KEYS.join(','));
  assert.ok(lines[1].includes('"/a,b"'));
  assert.ok(!csv.includes('# install_id='));
});

test('clampDays bounds the export window', () => {
  assert.equal(clampDays(undefined), 30);
  assert.equal(clampDays('0'), 1);
  assert.equal(clampDays('9999'), 365);
  assert.equal(clampDays('7'), 7);
  assert.equal(clampDays('all'), 'all');
  assert.equal(clampDays('ALL'), 'all');
});

test('toCsv is a single table pandas can load without comment= or skiprows', () => {
  const csv = toCsv(
    { install_id: INSTALL_ID_A, scope: 'teams', window: { days: 7, from: 'F', to: 'T' }, row_count: 0 },
    []
  );
  const lines = csv.trim().split('\n');
  assert.equal(lines[0], ROW_KEYS.join(','));
  assert.equal(lines.length, 1);
  assert.ok(!csv.includes('[object Object]'));
  assert.ok(!csv.includes('#'));
});

test('clampWindowEnd keeps a preview end, defaults to now, rejects bad input with status 400', () => {
  const now = new Date('2026-11-20T12:00:00Z');
  assert.equal(clampWindowEnd(undefined, now).toISOString(), now.toISOString());
  assert.equal(clampWindowEnd('', now).toISOString(), now.toISOString());
  assert.equal(clampWindowEnd('2026-11-19T08:30:00.000Z', now).toISOString(), '2026-11-19T08:30:00.000Z');
  assert.equal(clampWindowEnd('2030-01-01T00:00:00Z', now).toISOString(), now.toISOString(), 'future end becomes now');
  for (const bad of ['nonsense', '2000-01-01T00:00:00Z', ['2026-11-19T08:30:00Z'], 0]) {
    assert.throws(() => clampWindowEnd(bad, now), (e) => e.status === 400, `rejects ${JSON.stringify(bad)}`);
  }
});

test('ROW_KEYS are the published columns, in order', () => {
  assert.deepEqual(ROW_KEYS, [
    'pseudonym', 'team_role', 'event_type', 'timestamp', 'duration_ms', 'status', 'method', 'route', 'page', 'contribution', 'row_count',
    'rows_skipped', 'signals', 'signals_planned', 'files', 'bytes', 'mode', 'runner', 'exit_code', 'failure',
  ]);
});

test('scrubRow exports the screen name of a page view, never its path or an ID-like name', () => {
  const view = (metadata, event_type = 'page.view') =>
    scrubRow({ user_id: 1, event_type, timestamp: new Date(0), metadata }, Buffer.from('k'));
  const row = view({ route_name: 'adminDatasetsEdit', path: '/admin/datasets/secret-study/edit' });
  assert.equal(row.page, 'adminDatasetsEdit');
  assert.ok(!JSON.stringify(row).includes('secret-study'));
  assert.equal(view({ route_name: 'someone@usc.edu' }).page, null);
  assert.equal(view({ route_name: '/projects/42' }).page, null);
  assert.equal(view({ route_name: 'docs' }, 'ai.chat').page, null);
});

test('scrubRow names the Help page only when the slug is a platform Help page', () => {
  const view = (path) =>
    scrubRow({ user_id: 1, event_type: 'page.view', timestamp: new Date(0), metadata: { route_name: 'docs', path } },
      Buffer.from('k'), new Set(['quick-start'])).page;
  assert.equal(view('/docs/quick-start?x=1#keys'), 'docs/quick-start');
  assert.equal(view('/docs/someone-private'), 'docs');
  assert.equal(view(null), 'docs');
});

test('scrubRow names a contribution only when it is published in the catalog', () => {
  const published = new Set(['w4h-sql-compute-mets']);
  const name = (event_type, metadata) =>
    scrubRow({ user_id: 1, event_type, timestamp: new Date(0), metadata }, Buffer.from('k'), new Set(), published)
      .contribution;
  assert.equal(name('contribution.run.succeeded', { contribution: 'w4h-sql-compute-mets' }), 'w4h-sql-compute-mets');
  assert.equal(name('contribution.run.failed', { contribution: 'smith-lab-draft' }), null);
  assert.equal(name('page.view', { route_name: 'contributionDetail', path: '/contributions/w4h-sql-compute-mets?x' }),
    'w4h-sql-compute-mets');
  assert.equal(name('api.request', { contribution: 'w4h-sql-compute-mets' }), null);
});
