import express from 'express';
import { authenticate, authenticateJwtOrApiKey } from '../auth.js';
import { isSuperAdmin } from '../lib/utils/user.js';
import {
  listContributions,
  getContribution,
  createContribution,
  updateContribution,
  deleteContribution,
  presentContribution,
} from '../lib/contributions.js';
import { startContributionRun, getContributionRun } from '../lib/contribution-runner.js';
import { assertCanIngestDataset } from '../lib/ingest-csv.js';
import {
  createUpload, loadUpload, saveUploadFile, deleteUploadFile, listUploadFiles, removeUpload,
  MAX_FILES, MAX_FILE_SIZE_BYTES, MAX_TOTAL_SIZE_BYTES,
} from '../lib/contribution-uploads.js';
import { inspectRepository } from '../lib/contributions-manifest.js';
import {
  checkContributionUpdates,
  previewOrPinContributionVersion,
} from '../lib/contributions-versions.js';
import { writeAuditLogSafe } from '../lib/utils/audit.js';
import { listSubmittedModules } from '../lib/team-modules.js';
import { query } from '../db.js';
import { listMeasures, addMeasure, resolveMeasure, ProvenanceError } from '../lib/signal-provenance.js';
import { acceptsFileUpload, fileInputForSlug, samplePackageForSlug } from '../lib/contribution-inputs.js';

const router = express.Router();

function requireSuperAdmin(req, res, next) {
  if (!isSuperAdmin(req.user?.role)) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  next();
}

function withPackageMeta(row) {
  const fileInput = fileInputForSlug(row?.slug);
  const samplePackage = samplePackageForSlug(row?.slug);
  let out = row;
  if (fileInput) out = { ...out, file_input: fileInput };
  // Sample-package importers: Select importer… shows the paired sample's manifest copy.
  if (samplePackage && !fileInput) out = { ...out, sample_package: samplePackage };
  return out;
}

function extensionsFor(upload) {
  const accept = fileInputForSlug(upload?.owner?.slug)?.accept;
  return Array.isArray(accept) && accept.length ? accept : ['csv'];
}

function presentRows(rows, req) {
  const includeAdminFields = isSuperAdmin(req.user?.role);
  return rows.map((row) => withPackageMeta(presentContribution(row, { includeAdminFields })));
}

function presentRow(row, req) {
  return withPackageMeta(presentContribution(row, { includeAdminFields: isSuperAdmin(req.user?.role) }));
}

router.get('/', authenticateJwtOrApiKey, list);
router.get('/runs/:id', authenticateJwtOrApiKey, getRun);
router.post('/inspect', authenticate, requireSuperAdmin, inspect);
router.post('/check-updates', authenticate, requireSuperAdmin, checkUpdates);
router.post('/:slug/update-version', authenticate, requireSuperAdmin, updateVersion);
// Admin-chosen files for importers that take them: stage, then run with upload_id.
router.post('/:slug/uploads', authenticateJwtOrApiKey, (req, res) => createUploadRoute(req, res));
router.get('/uploads/:uploadId', authenticateJwtOrApiKey, (req, res) => getUploadRoute(req, res));
router.put('/uploads/:uploadId/body', authenticateJwtOrApiKey, (req, res) => putUploadBody(req, res));
router.put('/uploads/:uploadId/files/:name', authenticateJwtOrApiKey, (req, res) => putUploadFile(req, res));
router.delete('/uploads/:uploadId/files/:name', authenticateJwtOrApiKey, (req, res) => deleteUploadFileRoute(req, res));
router.delete('/uploads/:uploadId', authenticateJwtOrApiKey, (req, res) => deleteUploadRoute(req, res));
// Measures (ADR-035): one platform-wide list; Super admin adds keys and tags catalog methods.
// Team submissions waiting for the catalog (ADR-037 A1). Super admin only.
router.get('/submissions', authenticate, requireSuperAdmin, async (req, res) => {
  try {
    res.json({ submissions: await listSubmittedModules() });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});
router.get('/measures', authenticateJwtOrApiKey, getMeasures);
router.post('/measures', authenticate, requireSuperAdmin, postMeasure);
router.get('/:slug', authenticateJwtOrApiKey, get);
router.post('/', authenticate, requireSuperAdmin, create);
router.post('/:slug/run', authenticateJwtOrApiKey, run);
router.patch('/:slug', authenticate, requireSuperAdmin, patch);
router.delete('/:slug', authenticate, requireSuperAdmin, remove);

async function list(req, res) {
  try {
    const q = typeof req.query.q === 'string' ? req.query.q : '';
    const kind = typeof req.query.kind === 'string' ? req.query.kind : '';
    const language = typeof req.query.language === 'string' ? req.query.language : '';
    const includeUnpublished = isSuperAdmin(req.user?.role) && req.query.all === '1';
    const rows = await listContributions({ q, kind, language, includeUnpublished });
    res.json(presentRows(rows, req));
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to load contributions' });
  }
}

async function get(req, res) {
  try {
    const includeUnpublished = isSuperAdmin(req.user?.role);
    const row = await getContribution(req.params.slug, { withDocs: true, includeUnpublished });
    if (!row) return res.status(404).json({ error: 'Contribution not found' });
    res.json(presentRow(row, req));
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to load contribution' });
  }
}

async function create(req, res) {
  try {
    const result = await createContribution(req.body || {}, req.user?.id);
    if (!result.ok) return res.status(result.status || 400).json({ error: result.error });
    res.status(201).json(presentRow(result.row, req));
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to create contribution' });
  }
}

async function patch(req, res) {
  try {
    // Validate measure tags before changing anything.
    let measures = null;
    if (Array.isArray(req.body?.measures)) {
      measures = [];
      for (const m of req.body.measures) {
        const k = await resolveMeasure(m);
        if (k && !measures.includes(k)) measures.push(k);
      }
    }
    const result = await updateContribution(req.params.slug, req.body || {});
    if (!result.ok) return res.status(result.status || 400).json({ error: result.error });
    if (measures) {
      const r = await query(
        `UPDATE w4h.contributions SET measures = $2::text[], updated_at = NOW() WHERE id = $1 RETURNING measures`,
        [result.row.id, measures]
      );
      result.row.measures = r.rows[0]?.measures || measures;
      writeAuditLogSafe(req, {
        action: 'contribution.measures.update',
        resourceType: 'contribution',
        resourceId: result.row.slug,
        details: { measures },
      });
    }
    res.json(presentRow(result.row, req));
  } catch (e) {
    if (e instanceof ProvenanceError) return res.status(e.status).json({ error: e.message });
    res.status(500).json({ error: e.message || 'Failed to update contribution' });
  }
}

async function getMeasures(req, res) {
  try {
    res.json({ measures: await listMeasures() });
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to list measures' });
  }
}

async function postMeasure(req, res) {
  try {
    const m = await addMeasure(req.body || {}, req.user?.id);
    writeAuditLogSafe(req, { action: 'measure.create', resourceType: 'measure', resourceId: m.key, details: m });
    res.status(201).json(m);
  } catch (e) {
    if (e instanceof ProvenanceError) return res.status(e.status).json({ error: e.message });
    res.status(500).json({ error: e.message || 'Failed to add measure' });
  }
}

async function inspect(req, res) {
  try {
    const result = await inspectRepository(req.body || {});
    if (result.error) return res.status(400).json({ error: result.error });
    res.json(result);
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to inspect repository' });
  }
}

async function checkUpdates(req, res) {
  try {
    const slug = typeof req.body?.slug === 'string' ? req.body.slug.trim() : '';
    const result = await checkContributionUpdates({ slug: slug || undefined });
    if (!result.ok) return res.status(result.status || 400).json({ error: result.error });
    res.json({
      results: result.results,
      rows: presentRows(result.rows, req),
      updates: result.updates,
      without_releases: result.without_releases,
    });
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to check for updates' });
  }
}

async function updateVersion(req, res) {
  try {
    const repoRef = req.body?.repo_ref != null ? String(req.body.repo_ref).trim() : '';
    const confirm = req.body?.confirm === true;
    const result = await previewOrPinContributionVersion(req.params.slug, repoRef, { confirm });
    if (!result.ok) return res.status(result.status || 400).json({ error: result.error });
    res.json({
      preview: result.preview,
      row: presentRow(result.row, req),
    });
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to update contribution version' });
  }
}

async function remove(req, res) {
  try {
    const ok = await deleteContribution(req.params.slug);
    if (!ok) return res.status(404).json({ error: 'Contribution not found' });
    res.json({ success: true });
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to delete contribution' });
  }
}

async function run(req, res) {
  try {
    const datasetId = String(req.body?.dataset_id || '').trim();
    if (!datasetId) return res.status(400).json({ error: 'dataset_id is required' });
    const mode = req.body?.mode === 'full' ? 'full' : 'update';
    const slug = req.params.slug;
    const uploadId = req.body?.upload_id ? String(req.body.upload_id) : null;
    let result;
    try {
      const options = req.body?.options ?? null;
      result = await startContributionRun({ slug, datasetId, user: req.user, mode, uploadId, options });
    } catch (e) {
      removeOwnUpload(req, uploadId, 'start_failed');
      throw e;
    }
    if (!result.ok) {
      // The run never started: its staged participant files are not needed.
      removeOwnUpload(req, uploadId, 'start_failed');
      return res.status(result.status || 400).json({ error: result.error });
    }
    if (result.runKind === 'sql') {
      const sql = result.sqlResult;
      writeAuditLogSafe(req, {
        action: sql?.ok && sql.write_back ? 'dataset.derive' : 'dataset.query',
        resourceType: 'dataset',
        resourceId: datasetId,
        details: {
          contribution_slug: slug,
          run_id: result.run.id,
          write_back: sql?.write_back ?? null,
          physical_table: sql?.physical_table ?? null,
          inserted: sql?.inserted ?? null,
          row_count: sql?.row_count ?? null,
        },
      });
    } else {
      writeAuditLogSafe(req, {
        action: mode === 'full' ? 'dataset.import.full_reimport' : 'dataset.import.update',
        resourceType: 'dataset',
        resourceId: datasetId,
        details: {
          contribution_slug: slug,
          run_id: result.run.id,
          mode,
          // Counts only (never file names): what was staged for this import.
          ...(result.upload ? { upload_files: result.upload.files, upload_bytes: result.upload.bytes } : {}),
          // Choices that were on (keys from contribution.yaml), e.g. full-resolution sensors.
          ...(result.options?.length ? { options: result.options } : {}),
        },
      });
    }
    res.status(202).json({ ...result.run, mode: result.runKind === 'import' ? mode : undefined });
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to start run' });
  }
}

// A run without upload_id still loads the bundled example. Uploads are
// accepted only when contribution.yaml declares an input of type `files`.

async function createUploadRoute(req, res) {
  try {
    const datasetId = String(req.body?.dataset_id || '').trim();
    if (!datasetId) return res.status(400).json({ error: 'dataset_id is required' });
    const contribution = await getContribution(req.params.slug, { includeUnpublished: isSuperAdmin(req.user?.role) });
    if (!contribution?.runnable || !acceptsFileUpload(contribution.slug)) {
      return res.status(404).json({ error: 'This contribution does not accept uploaded files' });
    }
    const access = await assertCanIngestDataset(req.user, datasetId);
    if (!access.ok) return res.status(access.status).json({ error: access.error });
    const { id } = createUpload({ user: req.user, slug: contribution.slug, datasetId });
    res.status(201).json({
      upload_id: id,
      limits: { max_files: MAX_FILES, max_file_bytes: MAX_FILE_SIZE_BYTES, max_total_bytes: MAX_TOTAL_SIZE_BYTES },
    });
  } catch (e) {
    console.error('contribution upload create:', e);
    res.status(500).json({ error: 'Failed to create upload' });
  }
}

function withUpload(handler) {
  return async (req, res) => {
    try {
      const upload = loadUpload(req.params.uploadId, req.user);
      if (!upload.ok) return res.status(upload.status).json({ error: upload.error });
      await handler(req, res, upload);
    } catch (e) {
      console.error('contribution upload:', e);
      res.status(500).json({ error: 'Upload request failed' });
    }
  };
}

const getUploadRoute = withUpload(async (_req, res, upload) => {
  res.json({ files: listUploadFiles(upload.dir) });
});

const putUploadFile = withUpload(async (req, res, upload) => {
  const result = await saveUploadFile(upload.dir, req.params.name, req, { extensions: extensionsFor(upload) });
  if (!result.ok) return res.status(result.status).json({ error: result.error });
  res.json({ name: result.name, size: result.size });
});

const putUploadBody = withUpload(async (req, res, upload) => {
  const rawName = Array.isArray(req.query.name) ? req.query.name[0] : req.query.name;
  const result = await saveUploadFile(upload.dir, rawName, req, { relative: true, extensions: extensionsFor(upload) });
  if (!result.ok) return res.status(result.status).json({ error: result.error });
  res.json({ name: result.name, size: result.size });
});

const deleteUploadFileRoute = withUpload(async (req, res, upload) => {
  if (!deleteUploadFile(upload.dir, req.params.name)) return res.status(400).json({ error: 'Invalid file name' });
  res.json({ success: true });
});

const deleteUploadRoute = withUpload(async (req, res) => {
  // The app cancels (closed/cleared) or discards a partial upload that failed.
  const reason = ['upload_failed', 'start_failed'].includes(req.query.reason) ? req.query.reason : 'cancelled';
  removeUpload(req.params.uploadId, { reason, req });
  res.json({ success: true });
});

/** Delete an upload only if it is this user's (an id in a request body proves nothing). */
function removeOwnUpload(req, uploadId, reason) {
  if (!uploadId) return;
  try {
    if (loadUpload(uploadId, req.user).ok) removeUpload(uploadId, { reason, req });
  } catch (e) {
    console.error('contribution upload cleanup:', e.message);
  }
}

async function getRun(req, res) {
  try {
    const row = await getContributionRun(req.params.id);
    if (!row) return res.status(404).json({ error: 'Run not found' });
    res.json(row);
  } catch (e) {
    res.status(500).json({ error: e.message || 'Failed to load run' });
  }
}

export default router;
