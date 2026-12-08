/**
 * File uploads for importer contributions that take user-selected files (e.g.
 * w4h-fitbit-csv-file-importer). The Admin's files are staged in a folder on a volume
 * shared with the `notebooks` runner; the module reads them via W4H_DATA_DIR.
 *
 * Layout: <UPLOADS_ROOT>/<upload id>/  .owner.json  <files>.csv
 * No database rows — ownership lives in .owner.json.
 *
 * Streams each file straight to disk (no multipart parser, no buffering), so the 1M+ row
 * intraday exports are fine.
 */
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { writeAuditLogSafe } from './utils/audit.js';
import { Transform } from 'stream';
import { pipeline } from 'stream/promises';
export const UPLOADS_ROOT = process.env.CONTRIBUTION_UPLOADS_ROOT
  || path.join(os.tmpdir(), 'w4h-contribution-uploads');

// Same limits the old in-browser importer enforced.
// A single EmbracePlus subject is one CSV per biomarker per day (often 300+),
// plus Avro the dialog ignores. The cap has to fit participant_data, not a handful of files.
export const MAX_FILES = 10000;
// Every extension any importer may declare in `accept` (contribution-inputs.js ACCEPT_RE).
const UPLOAD_EXTENSIONS = ['csv', 'txt', 'tsv', 'zip', 'avro'];

function envByteCap(name) {
  const raw = process.env[name];
  if (raw == null || String(raw).trim() === '') return 0;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : 0;
}

// 0 = no W4H cap (self-hosted; Postgres disk is the limit). Hosted sets
// CONTRIBUTION_UPLOAD_MAX_BYTES for a managed quota. 0 is not "1 GB".
export const MAX_TOTAL_SIZE_BYTES = envByteCap('CONTRIBUTION_UPLOAD_MAX_BYTES');
export const MAX_FILE_SIZE_BYTES = envByteCap('CONTRIBUTION_UPLOAD_MAX_FILE_BYTES') || MAX_TOTAL_SIZE_BYTES;
// Staged uploads are copies of participant files (PHI): keep them only as long as an
// import needs them. Removed after the run; anything left (closed tab, failed start,
// API stopped mid-run) is deleted once untouched for this long (default 6 hours).
const DEFAULT_UPLOAD_TTL_HOURS = 6;
export const UPLOAD_TTL_MS = (() => {
  const hours = Number(process.env.CONTRIBUTION_UPLOAD_TTL_HOURS);
  return (Number.isFinite(hours) && hours > 0 ? hours : DEFAULT_UPLOAD_TTL_HOURS) * 60 * 60 * 1000;
})();
const SWEEP_EVERY_MS = Math.min(60 * 60 * 1000, Math.max(60 * 1000, Math.floor(UPLOAD_TTL_MS / 2)));

// Uploads an importer is reading right now (this process). The sweep never touches them.
const activeUploads = new Set();

const UPLOAD_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9 ._()-]*$/;
const OWNER_FILE = '.owner.json';

export function isValidUploadId(id) {
  return typeof id === 'string' && UPLOAD_ID_RE.test(id);
}

export function uploadDir(id) {
  if (!isValidUploadId(id)) throw new Error('Invalid upload id');
  return path.join(UPLOADS_ROOT, id);
}

/** The runner and API run as different users; both need to write into the folder. */
function shareable(target, mode) {
  try {
    fs.chmodSync(target, mode);
  } catch {
    // Not the owner (e.g. the volume root itself) — the image sets the right mode up front.
  }
}

/** Newest modification time in the upload (a long folder upload writes into subfolders). */
function lastTouchedMs(dir) {
  let newest = fs.statSync(dir).mtimeMs;
  for (const name of fs.readdirSync(dir)) {
    const full = path.join(dir, name);
    const st = fs.statSync(full);
    newest = Math.max(newest, st.isDirectory() ? lastTouchedMs(full) : st.mtimeMs);
  }
  return newest;
}

/** Delete uploads untouched for UPLOAD_TTL_MS that no importer is reading. Returns how many. */
export function sweepStaleUploads(now = Date.now()) {
  let removed = 0;
  try {
    for (const name of fs.readdirSync(UPLOADS_ROOT)) {
      if (!isValidUploadId(name) || activeUploads.has(name)) continue;
      try {
        if (now - lastTouchedMs(uploadDir(name)) > UPLOAD_TTL_MS) {
          if (removeUpload(name, { reason: 'expired' })) removed += 1;
        }
      } catch {
        // vanished mid-sweep, or unreadable — try again next time
      }
    }
  } catch {
    // no uploads folder yet
  }
  return removed;
}

let sweepTimer = null;

/** Sweep at API start and then on a timer, so leftovers expire even if nobody uploads again. */
export function startUploadSweeper() {
  if (sweepTimer) return;
  const run = () => {
    const n = sweepStaleUploads();
    if (n) console.log(`[uploads] removed ${n} expired upload(s)`);
  };
  run();
  sweepTimer = setInterval(run, SWEEP_EVERY_MS);
  sweepTimer.unref?.();
}

export function markUploadInUse(id) {
  if (isValidUploadId(id)) activeUploads.add(id);
}

export function createUpload({ user, slug, datasetId }) {
  fs.mkdirSync(UPLOADS_ROOT, { recursive: true });
  shareable(UPLOADS_ROOT, 0o770);
  sweepStaleUploads();
  const id = crypto.randomUUID();
  const dir = uploadDir(id);
  fs.mkdirSync(dir);
  shareable(dir, 0o770);
  fs.writeFileSync(
    path.join(dir, OWNER_FILE),
    JSON.stringify({ user_id: user.id, slug, dataset_id: datasetId, created_at: new Date().toISOString() })
  );
  return { id, dir };
}

/**
 * Returns { dir, owner } if the upload exists and belongs to this user. No
 * super-admin bypass: these are staged, not-yet-ingested participant CSVs
 * (PHI), and master's ingest path (lib/ingest-csv.js) deliberately dropped
 * its own super-admin bypass for the same reason — stay consistent with it.
 */
export function loadUpload(id, user) {
  if (!isValidUploadId(id)) return { ok: false, status: 400, error: 'Invalid upload id' };
  const dir = uploadDir(id);
  let owner;
  try {
    owner = JSON.parse(fs.readFileSync(path.join(dir, OWNER_FILE), 'utf8'));
  } catch {
    return { ok: false, status: 404, error: 'Upload not found or expired' };
  }
  if (owner.user_id !== user.id) {
    return { ok: false, status: 403, error: 'This upload belongs to another user' };
  }
  return { ok: true, dir, owner };
}

function walkUploadFiles(dir, prefix, out) {
  for (const name of fs.readdirSync(dir)) {
    if (name === OWNER_FILE || name.startsWith('.')) continue;
    const full = path.join(dir, name);
    const rel = prefix ? `${prefix}/${name}` : name;
    const st = fs.statSync(full);
    if (st.isDirectory()) walkUploadFiles(full, rel, out);
    else if (sanitizeRelativeUploadPath(rel, UPLOAD_EXTENSIONS)) out.push({ name: rel, size: st.size });
  }
}

export function listUploadFiles(dir) {
  const out = [];
  walkUploadFiles(dir, '', out);
  return out;
}

export function sanitizeFileName(raw) {
  return sanitizeRelativeUploadPath(path.basename(String(raw || '')), ['csv']);
}

/** Relative CSV path inside an upload (flat name or a folder the user dropped). */
export function sanitizeRelativeCsvPath(raw) {
  return sanitizeRelativeUploadPath(raw, ['csv']);
}

/** Relative upload path whose extension is one of `extensions` (`csv`, `zip`). */
export function sanitizeRelativeUploadPath(raw, extensions = ['csv']) {
  const name = String(raw || '').trim().replace(/\\/g, '/');
  if (!name || name.includes('\0') || name.startsWith('/')) return null;
  const parts = name.split('/').filter((part) => part.length > 0);
  if (!parts.length || parts.length > 30 || parts.join('/').length > 1024) return null;
  if (parts.some((part) => part === '.' || part === '..' || part.startsWith('.') || !SEGMENT_RE.test(part))) {
    return null;
  }
  const ext = parts[parts.length - 1].split('.').pop().toLowerCase();
  const allowed = new Set((extensions || []).map((item) => String(item || '').toLowerCase().replace(/^\./, '')));
  if (!allowed.has(ext)) return null;
  return parts.join('/');
}

function destinationInUpload(dir, name) {
  const dest = path.resolve(dir, ...name.split('/'));
  const root = path.resolve(dir);
  if (dest !== root && !dest.startsWith(root + path.sep)) return null;
  return dest;
}

/** Streams `req` into <dir>/<name>, enforcing per-file, total and count limits. */
export async function saveUploadFile(dir, rawName, req, { relative = false, extensions = ['csv'] } = {}) {
  const name = relative
    ? sanitizeRelativeUploadPath(rawName, extensions)
    : sanitizeRelativeUploadPath(path.basename(String(rawName || '')), extensions);
  if (!name) {
    const kinds = (extensions || ['csv']).join(' or ');
    return {
      ok: false,
      status: 400,
      error: `File must be a .${kinds} path (letters, digits, space . _ ( ) - and folders)`,
    };
  }
  const dest = destinationInUpload(dir, name);
  if (!dest) return { ok: false, status: 400, error: 'Invalid file name' };
  const existing = listUploadFiles(dir).filter((f) => f.name !== name);
  if (existing.length >= MAX_FILES) {
    return { ok: false, status: 413, error: `Too many files (limit ${MAX_FILES})` };
  }
  const usedBytes = existing.reduce((sum, f) => sum + f.size, 0);

  let bytes = 0;
  let limitError = null;
  const counter = new Transform({
    transform(chunk, _enc, cb) {
      bytes += chunk.length;
      if (MAX_FILE_SIZE_BYTES > 0 && bytes > MAX_FILE_SIZE_BYTES) {
        limitError = `"${name}" exceeds the ${Math.round(MAX_FILE_SIZE_BYTES / 1024 / 1024)}MB per-file limit`;
        return cb(new Error(limitError));
      }
      if (MAX_TOTAL_SIZE_BYTES > 0 && usedBytes + bytes > MAX_TOTAL_SIZE_BYTES) {
        limitError = `Files exceed the ${Math.round(MAX_TOTAL_SIZE_BYTES / 1024 / 1024)}MB combined upload limit`;
        return cb(new Error(limitError));
      }
      cb(null, chunk);
    },
  });

  const tmp = `${dest}.part`;
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  shareable(path.dirname(dest), 0o770);
  try {
    await pipeline(req, counter, fs.createWriteStream(tmp, { mode: 0o660 }));
  } catch (e) {
    fs.rmSync(tmp, { force: true });
    return { ok: false, status: limitError ? 413 : 400, error: limitError || `Upload failed: ${e.message}` };
  }
  if (bytes === 0) {
    fs.rmSync(tmp, { force: true });
    return { ok: false, status: 400, error: `"${name}" is empty` };
  }
  fs.renameSync(tmp, dest);
  shareable(dest, 0o660);
  return { ok: true, name, size: bytes };
}

export function deleteUploadFile(dir, rawName) {
  const name = sanitizeRelativeUploadPath(rawName, UPLOAD_EXTENSIONS)
    || sanitizeRelativeUploadPath(path.basename(String(rawName || '')), UPLOAD_EXTENSIONS);
  if (!name) return false;
  const dest = destinationInUpload(dir, name);
  if (!dest) return false;
  fs.rmSync(dest, { force: true });
  return true;
}

/** Reasons recorded in the audit log when an upload is deleted. */
export const UPLOAD_REMOVE_REASONS = ['after_run', 'start_failed', 'cancelled', 'upload_failed', 'expired'];

/**
 * Delete an upload and audit it (`contribution.upload.delete`: reason, file count and
 * bytes — never file names or contents). Returns that summary, or null if it was gone.
 */
export function removeUpload(id, { reason = 'cancelled', req = null } = {}) {
  if (!isValidUploadId(id)) return null;
  activeUploads.delete(id);
  const dir = uploadDir(id);
  if (!fs.existsSync(dir)) return null;
  let owner = null;
  try {
    owner = JSON.parse(fs.readFileSync(path.join(dir, OWNER_FILE), 'utf8'));
  } catch {
    // owner file missing — still delete
  }
  let files = [];
  try {
    files = listUploadFiles(dir);
  } catch {
    // unreadable — still delete
  }
  fs.rmSync(dir, { recursive: true, force: true });
  const summary = {
    reason: UPLOAD_REMOVE_REASONS.includes(reason) ? reason : 'cancelled',
    files: files.length,
    bytes: files.reduce((n, f) => n + f.size, 0),
  };
  writeAuditLogSafe(req, {
    userId: owner?.user_id ?? null,
    action: 'contribution.upload.delete',
    resourceType: 'contribution_upload',
    resourceId: id,
    details: { ...summary, contribution_slug: owner?.slug ?? null, dataset_id: owner?.dataset_id ?? null },
  });
  return summary;
}
