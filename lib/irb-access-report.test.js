import { test } from 'node:test';
import assert from 'node:assert/strict';
import { categorizeAction, parsePeriod, summarizeEvents, reportToCsv } from './irb-access-report.js';

test('categorizeAction sorts the audit vocabulary into report sections', () => {
  assert.equal(categorizeAction('dataset.query'), 'data_access');
  assert.equal(categorizeAction('project.query'), 'data_access');
  assert.equal(categorizeAction('dataset.import.csv'), 'data_change');
  assert.equal(categorizeAction('dataset.derive'), 'data_change');
  assert.equal(categorizeAction('project.member.remove'), 'access_change');
  assert.equal(categorizeAction('project.dataset.unlink'), 'access_change');
  assert.equal(categorizeAction('sharing.revoke'), 'access_change');
  assert.equal(categorizeAction('user.api_key.reveal_denied'), 'denied');
  assert.equal(categorizeAction('project.page.update'), 'other');
  // Reading the audit log or this report is not study activity.
  assert.equal(categorizeAction('audit.view'), null);
  assert.equal(categorizeAction('project.irb_report.export'), null);
});

test('parsePeriod defaults to 365 days and checks ranges', () => {
  const p = parsePeriod({});
  assert.equal(Math.round((p.to - p.from) / 86400000), 365);
  const q = parsePeriod({ from: '2026-01-01', to: '2026-01-31' });
  assert.equal(q.from.toISOString(), '2026-01-01T00:00:00.000Z');
  assert.equal(q.to.toISOString(), '2026-02-01T00:00:00.000Z'); // end date is inclusive
  assert.throws(() => parsePeriod({ from: '2026-02-01', to: '2026-01-01' }), RangeError);
  assert.throws(() => parsePeriod({ from: '01/02/2026' }), RangeError);
  assert.throws(() => parsePeriod({ from: '2010-01-01', to: '2026-01-01' }), RangeError);
});

const ROWS = [
  { timestamp: '2026-03-01T10:00:00Z', user_id: 1, action: 'dataset.query', resource_type: 'dataset', resource_id: 'ds1', details: { auth_via: 'jwt' } },
  { timestamp: '2026-03-02T10:00:00Z', user_id: 1, action: 'dataset.query', resource_type: 'dataset', resource_id: 'ds1', details: { auth_via: 'api_key' } },
  { timestamp: '2026-03-03T10:00:00Z', user_id: 2, action: 'dataset.import.csv', resource_type: 'dataset', resource_id: 'ds1', details: null },
  { timestamp: '2026-03-04T10:00:00Z', user_id: 2, action: 'project.member.remove', resource_type: 'project_member', resource_id: '3', details: { project_id: 'p1' } },
  { timestamp: '2026-03-05T10:00:00Z', user_id: 1, action: 'audit.view', resource_type: 'audit_log', resource_id: null, details: null },
  { timestamp: '2026-03-06T10:00:00Z', user_id: 1, action: 'project.page.update', resource_type: 'project', resource_id: 'p1', details: null },
];

test('summarizeEvents counts per person and per section', () => {
  const s = summarizeEvents(ROWS, {
    people: [{ user_id: 1 }, { user_id: 2 }, { user_id: 3 }],
    datasets: [{ id: 'ds1', name: 'Wrist study' }],
  });
  assert.deepEqual(s.totals, { data_access: 2, data_change: 1, access_change: 1, denied: 0, other: 1 });
  const u1 = s.by_user.find((u) => u.user_id === 1);
  assert.equal(u1.data_access_count, 2);
  assert.deepEqual(u1.via, { app: 1, api_key: 1, unknown: 0 });
  assert.deepEqual(u1.datasets, ['Wrist study']);
  assert.equal(u1.first_access, '2026-03-01T10:00:00.000Z');
  assert.equal(u1.last_access, '2026-03-02T10:00:00.000Z');
  const u3 = s.by_user.find((u) => u.user_id === 3);
  assert.equal(u3.data_access_count, 0); // listed even with no activity
  assert.equal(s.access_changes.length, 1);
  assert.equal(s.access_changes[0].subject_user_id, 3);
  assert.deepEqual(s.other_activity, [{ action: 'project.page.update', count: 1 }]);
  assert.equal(s.events.length, 5); // audit.view excluded
});

test('reportToCsv has a header block and neutralizes formulas', () => {
  const s = summarizeEvents(ROWS.slice(0, 1), { datasets: [{ id: 'ds1', name: '=HYPERLINK("x")' }] });
  const csv = reportToCsv({
    project: { name: 'Study, A', irb_protocol_id: 'HS-1' },
    period: { from: 'a', to: 'b' },
    generated_at: 'now',
    generated_by: { email: 'pi@example.org' },
    people: [{ user_id: 1, name: 'Ana', email: 'ana@example.org', relation: 'Admin' }],
    events: s.events,
  });
  const lines = csv.trim().split('\n');
  assert.equal(lines[0], '"# IRB access report: Study, A"'); // quoted: the name has a comma
  assert.match(lines[4], /^timestamp_utc,/);
  assert.match(lines[5], /Ana,ana@example.org,Admin,data_access,dataset.query/);
  assert.match(lines[5], /"'=HYPERLINK\(""x""\)"/);
});
