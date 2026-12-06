/**
 * Signal provenance registry (ADR-035): what each signal in a dataset is, what produced it,
 * who can see it and whether it has been checked.
 *
 * - Every producer writes one row: imports and REDCap (dataset-wide), catalog contributions
 *   (dataset-wide, reviewed), saved queries (project-only, unreviewed).
 * - Project-only signals are hidden from other projects linked to the same dataset until a
 *   project member validates them and someone with ingest rights shares them with the dataset.
 * - Measures (`w4h.measures`) are one platform-wide list; reviewed methods are found by measure.
 */
import { query } from '../db.js';
import { canReadProject, getMembership, canManageProject } from './project-access.js';
import { assertCanIngestDataset } from './ingest-csv.js';

export class ProvenanceError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

const isMissingRelation = (e) => e?.code === '42P01' || /relation .* does not exist/i.test(String(e?.message));

/** Validate a measure key against the registry; '' / null → null. Throws on unknown keys. */
export async function resolveMeasure(key) {
  const k = String(key || '').trim().toLowerCase();
  if (!k) return null;
  const r = await query(`SELECT key FROM w4h.measures WHERE key = $1`, [k]);
  if (!r.rowCount) throw new ProvenanceError(`Unknown measure “${k}”. Choose one from the measures list or ask a Super admin to add it.`);
  return k;
}

export async function listMeasures() {
  const r = await query(
    `SELECT m.key, m.label, m.unit, m.description,
            COALESCE(array_agg(c.slug ORDER BY c.slug) FILTER (WHERE c.slug IS NOT NULL), ARRAY[]::text[]) AS contributions
       FROM w4h.measures m
       LEFT JOIN w4h.contributions c ON m.key = ANY(c.measures) AND c.status = 'published'
      GROUP BY m.key
      ORDER BY m.label`
  );
  return r.rows;
}

export async function addMeasure({ key, label, unit, description }, userId) {
  const k = String(key || '').trim().toLowerCase();
  if (!/^[a-z][a-z0-9_]{1,40}$/.test(k)) throw new ProvenanceError('key must be lowercase letters, digits and underscores, starting with a letter');
  if (!String(label || '').trim()) throw new ProvenanceError('label is required');
  const r = await query(
    `INSERT INTO w4h.measures (key, label, unit, description, created_by)
     VALUES ($1, $2, $3, $4, $5)
     ON CONFLICT (key) DO NOTHING
     RETURNING key, label, unit, description`,
    [k, String(label).trim().slice(0, 120), unit ? String(unit).slice(0, 30) : null, description ? String(description).slice(0, 500) : null, userId ?? null]
  );
  if (!r.rowCount) throw new ProvenanceError(`Measure “${k}” already exists`, 409);
  return r.rows[0];
}

/**
 * Upsert the registry row for a signal. `reset` (default true) clears validation and sharing:
 * new content must be checked again.
 */
export async function recordProvenance(datasetId, signal, {
  kind, producer = {}, measure = null, sources = [], generatedBy = null, projectId = null,
  visibility, reviewStatus, userId = null,
}) {
  const vis = visibility || (kind === 'query' ? 'project' : 'dataset');
  const review = reviewStatus || (kind === 'query' ? 'unreviewed' : kind === 'contribution' ? 'reviewed' : 'source');
  try {
    await query(
      `INSERT INTO w4h.signal_provenance
         (dataset_id, signal, producer_kind, producer, measure_key, sources, generated_by, project_id,
          visibility, review_status, created_by)
       VALUES ($1, $2, $3, $4::jsonb, $5, $6::jsonb, $7, $8::uuid, $9, $10, $11)
       ON CONFLICT (dataset_id, signal) DO UPDATE SET
         producer_kind = EXCLUDED.producer_kind,
         producer = EXCLUDED.producer,
         measure_key = EXCLUDED.measure_key,
         sources = EXCLUDED.sources,
         generated_by = EXCLUDED.generated_by,
         project_id = EXCLUDED.project_id,
         visibility = EXCLUDED.visibility,
         review_status = EXCLUDED.review_status,
         validation_note = NULL, validated_by = NULL, validated_at = NULL,
         shared_by = NULL, shared_at = NULL,
         created_by = EXCLUDED.created_by,
         updated_at = CURRENT_TIMESTAMP`,
      [String(datasetId), String(signal), kind, JSON.stringify(producer || {}), measure,
        JSON.stringify(sources || []), generatedBy, projectId, vis, review, userId]
    );
  } catch (e) {
    if (!isMissingRelation(e)) throw e;
  }
}

/** Registry rows for a dataset, keyed by signal name. */
export async function provenanceFor(datasetId) {
  try {
    const r = await query(
      `SELECT p.*, m.label AS measure_label, pr.name AS project_name
         FROM w4h.signal_provenance p
         LEFT JOIN w4h.measures m ON m.key = p.measure_key
         LEFT JOIN w4h.projects pr ON pr.id = p.project_id
        WHERE p.dataset_id = $1`,
      [String(datasetId)]
    );
    return new Map(r.rows.map((row) => [row.signal, row]));
  } catch (e) {
    if (isMissingRelation(e)) return new Map();
    throw e;
  }
}

/**
 * Signals of a dataset this viewer must not see (project-only signals of other projects).
 * viewer: { projectId } → exact (the project's own + dataset-wide);
 *         { user }      → any project the user takes part in (dataset screens with no project).
 * No viewer → nothing hidden (internal callers: summaries, catalog runs).
 */
export async function hiddenSignals(datasetId, viewer) {
  if (!viewer) return new Set();
  let rows;
  try {
    rows = (await query(
      `SELECT signal, project_id FROM w4h.signal_provenance WHERE dataset_id = $1 AND visibility = 'project'`,
      [String(datasetId)]
    )).rows;
  } catch (e) {
    if (isMissingRelation(e)) return new Set();
    throw e;
  }
  const hidden = new Set();
  const cache = new Map();
  for (const r of rows) {
    const owner = r.project_id ? String(r.project_id) : null;
    if (viewer.projectId) {
      if (owner !== String(viewer.projectId)) hidden.add(r.signal);
      continue;
    }
    if (!owner || !viewer.user) {
      hidden.add(r.signal);
      continue;
    }
    if (!cache.has(owner)) cache.set(owner, await canReadProject(owner, viewer.user));
    if (!cache.get(owner)) hidden.add(r.signal);
  }
  return hidden;
}

/** Physical tables (schema.table) a project's scoped SQL role must not read. */
export async function hiddenTablesForProject(projectId) {
  try {
    const r = await query(
      `SELECT t.physical_schema, t.physical_table
         FROM w4h.signal_provenance p
         JOIN w4h.tables t ON t.dataset_id = p.dataset_id AND t.name = p.signal
         JOIN w4h.project_datasets pd ON pd.dataset_id = p.dataset_id AND pd.project_id = $1::uuid
        WHERE p.visibility = 'project'
          AND (p.project_id IS NULL OR p.project_id <> $1::uuid)
          AND t.physical_schema IS NOT NULL AND t.physical_table IS NOT NULL`,
      [String(projectId)]
    );
    return r.rows.map((x) => [x.physical_schema, x.physical_table]);
  } catch (e) {
    if (isMissingRelation(e)) return [];
    throw e;
  }
}

/**
 * Reviewed ways to get a measure: catalog contributions that compute it, and signals in the
 * dataset already produced by one. Used for "catalog first" (agent) and the save card.
 */
export async function reviewedProducers(measure, datasetId) {
  const key = String(measure || '').trim().toLowerCase();
  if (!key) return { contributions: [], signals: [] };
  const contributions = (await query(
    `SELECT slug, title, kind, version, runnable
       FROM w4h.contributions
      WHERE $1 = ANY(measures) AND status = 'published'
      ORDER BY title`,
    [key]
  ).catch(() => ({ rows: [] }))).rows;
  let signals = [];
  if (datasetId) {
    signals = (await query(
      `SELECT signal, producer FROM w4h.signal_provenance
        WHERE dataset_id = $1 AND measure_key = $2 AND review_status = 'reviewed'`,
      [String(datasetId), key]
    ).catch(() => ({ rows: [] }))).rows.map((r) => ({ signal: r.signal, slug: r.producer?.slug || null, version: r.producer?.version || null }));
  }
  return { contributions, signals };
}

async function rowFor(datasetId, signal) {
  const r = await query(
    `SELECT * FROM w4h.signal_provenance WHERE dataset_id = $1 AND signal = $2`,
    [String(datasetId), String(signal)]
  );
  if (!r.rowCount) throw new ProvenanceError('No provenance recorded for that signal', 404);
  return r.rows[0];
}

/** Project owners and editors (and the team's Admin) of the signal's own project may validate. */
async function canEditInProject(projectId, user) {
  if (await canManageProject(projectId, user)) return true;
  const m = await getMembership(projectId, user?.id);
  return !!m && m.role === 'editor';
}

export async function validateSignal({ datasetId, signal, projectId, user, note }) {
  const row = await rowFor(datasetId, signal);
  if (row.producer_kind !== 'query') throw new ProvenanceError('Only saved query results are validated here; catalog methods are reviewed in the catalog');
  if (!row.project_id || String(row.project_id) !== String(projectId)) throw new ProvenanceError('This signal belongs to another project', 403);
  if (!(await canEditInProject(projectId, user))) throw new ProvenanceError('Only project owners and editors can validate a signal', 403);
  const text = String(note || '').trim();
  if (text.length < 3) throw new ProvenanceError('Say how you checked it (a short note)');
  await query(
    `UPDATE w4h.signal_provenance
        SET review_status = 'validated', validation_note = $3, validated_by = $4, validated_at = CURRENT_TIMESTAMP,
            updated_at = CURRENT_TIMESTAMP
      WHERE dataset_id = $1 AND signal = $2`,
    [String(datasetId), String(signal), text.slice(0, 1000), user.id]
  );
  return rowFor(datasetId, signal);
}

/** Share with every project linked to the dataset, or take it back to its own project. */
export async function setSignalVisibility({ datasetId, signal, projectId, user, visibility }) {
  if (!['project', 'dataset'].includes(visibility)) throw new ProvenanceError('visibility must be project or dataset');
  const row = await rowFor(datasetId, signal);
  if (row.producer_kind !== 'query') throw new ProvenanceError('Imported data and catalog outputs are always visible to the dataset');
  if (!row.project_id || String(row.project_id) !== String(projectId)) throw new ProvenanceError('This signal belongs to another project', 403);
  const ingest = await assertCanIngestDataset(user, datasetId);
  if (!ingest.ok) throw new ProvenanceError('Only someone who can add data to this dataset (its team Admin, or a project owner on that team) can share a signal with it', 403);
  if (visibility === 'dataset' && row.review_status !== 'validated') {
    throw new ProvenanceError('Validate the signal (with a note on how it was checked) before sharing it');
  }
  await query(
    `UPDATE w4h.signal_provenance
        SET visibility = $3,
            shared_by = CASE WHEN $3 = 'dataset' THEN $4 ELSE NULL END,
            shared_at = CASE WHEN $3 = 'dataset' THEN CURRENT_TIMESTAMP ELSE NULL END,
            updated_at = CURRENT_TIMESTAMP
      WHERE dataset_id = $1 AND signal = $2`,
    [String(datasetId), String(signal), visibility, user.id]
  );
  return rowFor(datasetId, signal);
}

/** Tag (or untag) a saved query signal with a measure; validation is cleared. */
export async function setSignalMeasure({ datasetId, signal, projectId, user, measure }) {
  const row = await rowFor(datasetId, signal);
  if (row.producer_kind !== 'query') throw new ProvenanceError('Catalog outputs take their measure from the contribution');
  if (!row.project_id || String(row.project_id) !== String(projectId)) throw new ProvenanceError('This signal belongs to another project', 403);
  if (!(await canEditInProject(projectId, user))) throw new ProvenanceError('Only project owners and editors can change this', 403);
  const key = await resolveMeasure(measure);
  await query(
    `UPDATE w4h.signal_provenance
        SET measure_key = $3,
            review_status = CASE WHEN measure_key IS DISTINCT FROM $3 THEN 'unreviewed' ELSE review_status END,
            updated_at = CURRENT_TIMESTAMP
      WHERE dataset_id = $1 AND signal = $2`,
    [String(datasetId), String(signal), key]
  );
  return rowFor(datasetId, signal);
}

/** What screens and tools show for one signal. */
export function provenanceView(row) {
  if (!row) return null;
  return {
    kind: row.producer_kind,
    producer: row.producer || {},
    measure: row.measure_key || null,
    measure_label: row.measure_label || null,
    sources: row.sources || [],
    generated_by: row.generated_by || null,
    project_id: row.project_id ? String(row.project_id) : null,
    project_name: row.project_name || null,
    visibility: row.visibility,
    review_status: row.review_status,
    validation_note: row.validation_note || null,
    validated_at: row.validated_at || null,
    shared_at: row.shared_at || null,
    imported_at: row.updated_at
      ? (row.updated_at instanceof Date ? row.updated_at.toISOString() : String(row.updated_at))
      : null,
  };
}
