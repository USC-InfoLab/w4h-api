// Staged uploads are participant files: they must not outlive the import (HIPAA disposal).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// Never write this test's audit rows into a real database.
for (const k of Object.keys(process.env)) if (/^(DB_|PG)/.test(k)) delete process.env[k];

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w4h-uploads-test-'));
process.env.CONTRIBUTION_UPLOADS_ROOT = root;
process.env.CONTRIBUTION_UPLOAD_TTL_HOURS = '6';
const uploads = await import('./contribution-uploads.js');

const user = { id: 1 };

function stage(name = 'P01/a.csv', body = 'time,glucose\n') {
  const { id, dir } = uploads.createUpload({ user, slug: 'demo', datasetId: 'ds1' });
  const file = path.join(dir, ...name.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, body);
  return { id, dir, file };
}

function age(target, hours) {
  const t = new Date(Date.now() - hours * 3600 * 1000);
  for (const p of [target, ...fs.readdirSync(target, { recursive: true }).map((n) => path.join(target, n))]) {
    fs.utimesSync(p, t, t);
  }
}

test('removeUpload deletes the folder and reports counts, not names', () => {
  const { id, dir } = stage('P01/a.csv', 'x'.repeat(10));
  const summary = uploads.removeUpload(id, { reason: 'after_run' });
  assert.deepEqual(summary, { reason: 'after_run', files: 1, bytes: 10 });
  assert.equal(fs.existsSync(dir), false);
  assert.equal(uploads.removeUpload(id), null, 'already gone');
});

test('sweep removes uploads untouched past the expiry, keeps recent and in-use ones', () => {
  const old = stage();
  const fresh = stage();
  const inUse = stage();
  age(old.dir, 7);
  age(inUse.dir, 7);
  uploads.markUploadInUse(inUse.id);

  assert.equal(uploads.sweepStaleUploads(), 1);
  assert.equal(fs.existsSync(old.dir), false);
  assert.equal(fs.existsSync(fresh.dir), true);
  assert.equal(fs.existsSync(inUse.dir), true, 'an importer is reading it');

  uploads.removeUpload(inUse.id, { reason: 'after_run' });
  uploads.removeUpload(fresh.id);
});

test('a recent write deep in a folder upload keeps it alive', () => {
  const { id, dir, file } = stage('Study/P01/a.csv');
  age(dir, 7);
  const now = new Date();
  fs.utimesSync(file, now, now);
  assert.equal(uploads.sweepStaleUploads(), 0);
  uploads.removeUpload(id);
});

test('unknown reasons are recorded as cancelled', () => {
  const { id } = stage();
  assert.equal(uploads.removeUpload(id, { reason: 'whatever' }).reason, 'cancelled');
});

test.after(() => fs.rmSync(root, { recursive: true, force: true }));
