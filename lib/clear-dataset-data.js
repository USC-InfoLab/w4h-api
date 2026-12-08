/**
 * Wipe ingested GeoMTS tables for a dataset so a messy import can start over.
 * Catalog row, shares, project links, contribution_runs, and audit stay.
 */

import { getPool, query } from '../db.js';
import { quoteIdent } from './sql-ident.js';
import { assertCanIngestDataset, datasetSchemaName } from './ingest-csv.js';

const DROP_SCHEMA_RE = /^ds_[a-z0-9_]+$/;
const FORBIDDEN = new Set(['w4h', 'public', 'information_schema', 'pg_catalog', 'pg_toast']);

function isDroppableSchemaName(name) {
  const s = String(name || '').trim();
  if (!s || FORBIDDEN.has(s) || s.startsWith('pg_')) return false;
  return DROP_SCHEMA_RE.test(s);
}

async function schemasExclusiveToDataset(datasetId) {
  const expected = datasetSchemaName(datasetId);
  const listed = await query(
    `SELECT DISTINCT physical_schema AS schema
       FROM w4h.tables
      WHERE dataset_id = $1
        AND physical_schema IS NOT NULL
        AND btrim(physical_schema) <> ''`,
    [datasetId]
  );
  const candidates = new Set(
    [expected, ...listed.rows.map((r) => String(r.schema || '').trim())].filter(isDroppableSchemaName)
  );
  const exclusive = [];
  for (const schema of candidates) {
    const other = await query(
      `SELECT 1 FROM w4h.tables
        WHERE physical_schema = $1 AND dataset_id <> $2
        LIMIT 1`,
      [schema, datasetId]
    );
    if (!other.rowCount) exclusive.push(schema);
  }
  return exclusive;
}

async function clearDatasetImportedData(user, datasetId, { confirmName, confirm, allowArchived = false } = {}) {
  const access = await assertCanIngestDataset(user, datasetId, { allowArchived });
  if (!access.ok) return access;

  const meta = await query(
    `SELECT id, name FROM w4h.datasets WHERE id = $1`,
    [datasetId]
  );
  if (!meta.rowCount) {
    return { ok: false, status: 404, error: 'Dataset not found' };
  }
  const catalogName = String(meta.rows[0].name || '');
  if (confirm !== true) {
    return {
      ok: false,
      status: 400,
      error: 'Send confirm: true after typing the dataset name.',
    };
  }
  if (String(confirmName || '').trim() !== catalogName.trim()) {
    return {
      ok: false,
      status: 400,
      error: 'Type the dataset name exactly to confirm.',
    };
  }

  const tableCountRes = await query(
    `SELECT COUNT(*)::int AS n FROM w4h.tables WHERE dataset_id = $1`,
    [datasetId]
  );
  const tablesRemoved = tableCountRes.rows[0]?.n || 0;
  if (tablesRemoved === 0) {
    return {
      ok: false,
      status: 409,
      error: 'This dataset has no imported tables to clear.',
    };
  }

  const droppedSchemas = await schemasExclusiveToDataset(datasetId);
  const client = await getPool().connect();
  try {
    await client.query('BEGIN');
    for (const schema of droppedSchemas) {
      await client.query(`DROP SCHEMA IF EXISTS ${quoteIdent(schema)} CASCADE`);
    }
    await client.query(`DELETE FROM w4h.signal_provenance WHERE dataset_id = $1`, [datasetId]);
    await client.query(`DELETE FROM w4h.tables WHERE dataset_id = $1`, [datasetId]);
    await client.query(
      `UPDATE w4h.datasets
          SET summary = NULL, summary_updated_at = NULL, updated_at = NOW()
        WHERE id = $1`,
      [datasetId]
    );
    await client.query('COMMIT');
  } catch (err) {
    try {
      await client.query('ROLLBACK');
    } catch {
      /* ignore */
    }
    throw err;
  } finally {
    client.release();
  }

  return {
    ok: true,
    dataset_id: datasetId,
    dropped_schemas: droppedSchemas,
    tables_removed: tablesRemoved,
  };
}

export { clearDatasetImportedData, isDroppableSchemaName, datasetSchemaName };
