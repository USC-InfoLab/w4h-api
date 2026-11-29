import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import http from 'node:http';
import { PassThrough } from 'node:stream';
import test, { afterEach } from 'node:test';
import {
  monitorImporterRun, reapOrphanedRuns, runTotals, sqlRunMeta, startSqlContributionRun,
} from './contribution-runner.js';

function childProcess() {
  const child = new EventEmitter();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  return child;
}

function gate() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

const nextTurn = () => new Promise((resolve) => setImmediate(resolve));
const RUN_ROUTE = '/contributions/:slug/run';

function runStore({ failLog = 0, failProgress = 0, failFinal = 0, holdLog, holdProgress } = {}) {
  const row = { log: '', progress: null, status: 'running', exitCode: null };
  const writes = [];
  let logAttempts = 0;
  let progressAttempts = 0;
  let finalAttempts = 0;
  const persist = async (sql, params) => {
    if (sql.includes('SET log = log ||')) {
      writes.push('log');
      logAttempts++;
      if (logAttempts === 1 && holdLog) await holdLog;
      if (logAttempts <= failLog) throw new Error('log unavailable');
      row.log += params[1];
    } else if (sql.includes('SET progress =')) {
      writes.push('progress');
      progressAttempts++;
      if (progressAttempts === 1 && holdProgress) await holdProgress;
      if (progressAttempts <= failProgress) throw new Error('progress unavailable');
      row.progress = JSON.parse(params[1]);
    } else if (sql.includes('SET status =')) {
      writes.push('final');
      finalAttempts++;
      if (finalAttempts <= failFinal) throw new Error('database unavailable');
      row.log += params[3];
      row.status = params[1];
      row.exitCode = params[2];
      return {
        rowCount: 1,
        rows: [{ started_by: 7, started_at: new Date(1000), finished_at: new Date(1500), progress: row.progress }],
      };
    } else {
      throw new Error(`unexpected query: ${sql}`);
    }
    return { rowCount: 1 };
  };
  return { row, writes, persist, get finalAttempts() { return finalAttempts; } };
}

test('serializes output and progress before final status, while cleaning uploads promptly', async () => {
  const child = childProcess();
  const logGate = gate();
  const progressGate = gate();
  const store = runStore({ holdLog: logGate.promise, holdProgress: progressGate.promise });
  let refreshed = 0;
  let cleaned = 0;
  const finished = monitorImporterRun({
    runId: 'ordered', child, persist: store.persist,
    refreshSummary: () => { refreshed++; }, cleanupUpload: () => { cleaned++; },
  });
  const utf8 = Buffer.from('café\n');
  child.stdout.write(utf8.subarray(0, 4));
  child.stdout.write(utf8.subarray(4));
  child.stdout.write('@@PROGRESS@@ {"rows_done":1,"rows_total":2}\n');
  child.stdout.write('@@PROGRESS@@ {"rows_done":2,"rows_total":2}\nlast line');
  child.stderr.write('warning\n');
  child.emit('close', 0, null);
  try {
    await nextTurn();
    assert.deepEqual(store.writes, ['log'], 'later writes must wait for the first log');
    assert.equal(store.row.status, 'running');
    assert.equal(store.row.log, '');
    assert.equal(refreshed, 0);
    assert.equal(cleaned, 1, 'closed processes release uploads even while persistence stalls');

    logGate.release();
    await nextTurn();
    assert.deepEqual(store.writes, ['log', 'progress'], 'later progress must wait for earlier progress');
    assert.equal(store.row.log, 'café\n');
    assert.equal(store.row.progress, null);
    assert.equal(store.row.status, 'running');
    assert.equal(refreshed, 0);
    assert.equal(cleaned, 1);
  } finally {
    logGate.release();
    progressGate.release();
  }
  assert.equal(await finished, true);
  assert.equal(store.row.status, 'succeeded');
  assert.equal(store.row.exitCode, 0);
  // The stdout fragment is held until close; stderr is stored as it arrives.
  assert.equal(store.row.log, 'café\nwarning\nlast line\n');
  assert.deepEqual(store.row.progress, { rows_done: 2, rows_total: 2 });
  assert.deepEqual(store.writes, ['log', 'progress', 'progress', 'log', 'log', 'final']);
  assert.equal(refreshed, 1);
  assert.equal(cleaned, 1);
});

test('failed writes do not block later output, progress or finalization', async () => {
  const child = childProcess();
  const store = runStore({ failLog: 1, failProgress: 1 });
  const finished = monitorImporterRun({
    runId: 'write-failure', child, persist: store.persist,
    refreshSummary: () => {}, cleanupUpload: () => {},
  });
  child.stdout.write('lost line\n@@PROGRESS@@ {"rows_done":1}\nretained line\n@@PROGRESS@@ {"rows_done":2}\n');
  child.emit('close', 0, null);
  assert.equal(await finished, true);
  assert.equal(store.row.status, 'succeeded');
  assert.match(store.row.log, /^retained line\n/);
  assert.match(store.row.log, /run output incomplete: one or more log writes failed/);
  assert.deepEqual(store.row.progress, { rows_done: 2 });
  assert.deepEqual(store.writes, ['log', 'progress', 'log', 'progress', 'final']);
});

test('spawn error is finalized once on close, without exposing its path', async () => {
  const child = childProcess();
  const store = runStore();
  let refreshed = 0;
  let cleaned = 0;
  const events = [];
  const finished = monitorImporterRun({
    runId: 'spawn-error', child, persist: store.persist,
    refreshSummary: () => { refreshed++; }, cleanupUpload: () => { cleaned++; },
    recordUsage: (e) => events.push(e), runMeta: { runner: 'local', mode: 'replace' },
  });
  child.emit('error', Object.assign(new Error('/private/run.sh not found'), { code: 'ENOENT' }));
  child.emit('close', null, null);
  assert.equal(await finished, true);
  assert.equal(store.row.status, 'failed');
  assert.equal(store.row.exitCode, null);
  assert.match(store.row.log, /run\.sh failed to start \(ENOENT\)/);
  assert.doesNotMatch(store.row.log, /\/private/);
  assert.equal(store.finalAttempts, 1);
  assert.equal(refreshed, 0);
  assert.equal(cleaned, 1);
  assert.deepEqual(events.map((e) => [e.eventType, e.metadata]), [
    ['contribution.run.failed', { route: RUN_ROUTE, runner: 'local', mode: 'replace', failure: 'spawn_error' }],
  ]);
});

test('final update failure is reported once and does not refresh the summary', async () => {
  const child = childProcess();
  const store = runStore({ failFinal: 1 });
  let refreshed = 0;
  let cleaned = 0;
  const finished = monitorImporterRun({
    runId: 'final-failure', child, persist: store.persist,
    refreshSummary: () => { refreshed++; }, cleanupUpload: () => { cleaned++; },
  });
  child.stdout.write('last line\n');
  child.emit('close', 0, null);
  assert.equal(await finished, false);
  assert.equal(store.finalAttempts, 1);
  assert.equal(store.row.status, 'running');
  assert.equal(refreshed, 0);
  assert.equal(cleaned, 1);
});

test('progress failure alone does not mark output incomplete', async () => {
  const child = childProcess();
  const store = runStore({ failProgress: 1 });
  const finished = monitorImporterRun({
    runId: 'progress-failure', child, persist: store.persist,
    refreshSummary: () => {}, cleanupUpload: () => {},
  });
  child.stdout.write('kept\n@@PROGRESS@@ {"rows_done":1}\n');
  child.emit('close', 0, null);
  assert.equal(await finished, true);
  assert.equal(store.row.status, 'succeeded');
  assert.equal(store.row.log, 'kept\n');
  assert.equal(store.row.progress, null);
});

test('a stalled run does not block another run', async () => {
  const held = gate();
  const first = childProcess();
  const firstStore = runStore({ holdLog: held.promise });
  const firstFinished = monitorImporterRun({
    runId: 'independent-first', child: first, persist: firstStore.persist,
    refreshSummary: () => {}, cleanupUpload: () => {},
  });
  first.stdout.write('first\n');
  first.emit('close', 0, null);
  const second = childProcess();
  const secondStore = runStore();
  const secondFinished = monitorImporterRun({
    runId: 'independent-second', child: second, persist: secondStore.persist,
    refreshSummary: () => {}, cleanupUpload: () => {},
  });
  second.stdout.write('second\n');
  second.emit('close', 0, null);
  try {
    await nextTurn();
    assert.equal(firstStore.row.status, 'running');
    assert.equal(secondStore.row.status, 'succeeded');
    assert.equal(secondStore.row.log, 'second\n');
  } finally {
    held.release();
  }
  assert.deepEqual(await Promise.all([firstFinished, secondFinished]), [true, true]);
});

test('nonzero exit and signal termination preserve output without refreshing summaries', async () => {
  for (const [code, signal] of [[3, null], [null, 'SIGTERM']]) {
    const child = childProcess();
    const store = runStore();
    let refreshed = 0;
    let cleaned = 0;
    const events = [];
    const finished = monitorImporterRun({
      runId: `failed-${code}-${signal}`, child, persist: store.persist,
      refreshSummary: () => { refreshed++; }, cleanupUpload: () => { cleaned++; },
      recordUsage: (e) => events.push(e),
    });
    child.stdout.write('last line');
    child.emit('close', code, signal);
    assert.equal(await finished, true);
    assert.equal(store.row.status, 'failed');
    assert.equal(store.row.exitCode, code);
    assert.equal(store.row.log, `last line\n${signal ? '\n[run.sh terminated by signal SIGTERM]\n' : ''}`);
    assert.equal(store.finalAttempts, 1);
    assert.equal(refreshed, 0);
    assert.equal(cleaned, 1);
    assert.deepEqual(events.map((e) => e.metadata), [
      { route: RUN_ROUTE, failure: 'importer_exit', ...(code === null ? {} : { exit_code: code }) },
    ]);
  }
});

// --- SQL runs: exactly one event per run (F1).

function sqlStore({ failFirstSelect = false } = {}) {
  const sqls = [];
  let selects = 0;
  const persist = async (sql) => {
    sqls.push(sql);
    if (sql.includes('INSERT INTO')) return { rowCount: 1, rows: [{ id: 'sql-run', status: 'running' }] };
    if (sql.includes('UPDATE')) {
      return { rowCount: 1, rows: [{ started_by: 7, started_at: new Date(1000), finished_at: new Date(1200) }] };
    }
    if (failFirstSelect && ++selects === 1) throw new Error('read timed out');
    return { rowCount: 1, rows: [{ id: 'sql-run', status: 'succeeded' }] };
  };
  return { sqls, persist };
}

test('SQL run: a status read failing after a recorded finalize does not re-finalize it as failed', async () => {
  const store = sqlStore({ failFirstSelect: true });
  const events = [];
  const out = await startSqlContributionRun({
    slug: 's', datasetId: 'd', user: { id: 7 }, contribution: {},
    persist: store.persist, runSql: async () => ({ ok: true, write_back: true, inserted: 9 }),
    recordUsage: (e) => events.push(e), refreshSummary: () => {},
  });
  assert.deepEqual(events.map((e) => e.eventType), ['contribution.run.succeeded']);
  assert.ok(!store.sqls.some((q) => q.includes("status = 'failed'")), 'row not flipped to failed');
  assert.equal(out.run.status, 'succeeded');
});

test('SQL run: a thrown job records one failed sql_error event', async () => {
  const store = sqlStore();
  const events = [];
  await startSqlContributionRun({
    slug: 's', datasetId: 'd', user: { id: 7 }, contribution: {},
    persist: store.persist, runSql: async () => { throw new Error('relation does not exist'); },
    recordUsage: (e) => events.push(e), refreshSummary: () => {},
  });
  assert.deepEqual(events.map((e) => [e.eventType, e.durationMs, e.metadata]), [
    ['contribution.run.failed', 200, { route: RUN_ROUTE, runner: 'sql', exit_code: 1, failure: 'sql_error' }],
  ]);
});

test('a trailing progress snapshot without inserted does not hide the signal count (F3)', async () => {
  const child = childProcess();
  const store = runStore();
  const events = [];
  const finished = monitorImporterRun({
    runId: 'snapshot-no-inserted', child, persist: store.persist,
    refreshSummary: () => {}, cleanupUpload: () => {}, recordUsage: (e) => events.push(e),
  });
  child.stdout.write('@@PROGRESS@@ {"signal_index":1,"inserted":10,"skipped":1}\n@@PROGRESS@@ {"signal_index":1,"rows_done":20}\n');
  child.emit('close', 0, null);
  assert.equal(await finished, true);
  assert.deepEqual(events[0].metadata, { route: RUN_ROUTE, exit_code: 0, row_count: 10, rows_skipped: 1, signals: 1 });
});
