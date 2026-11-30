/**
 * Derived signals (ADR-034 §6): a saved query result becomes a new GeoMTS table in the
 * dataset, like METs. The query is re-run as the project's scoped read-only role; W4H
 * writes the rows itself into ds_<id>.derived_<name> and records provenance in
 * w4h.tables.mapping_json.derived. Imported (original) signals are never overwritten.
 */
import { query } from '../db.js';
import { importCsvBatch, assertCanIngestDataset, datasetSchemaName } from './ingest-csv.js';
import { validateIdent, quoteIdent } from './sql-ident.js';
import {
  runScopedQuery,
  sourceRelations,
  ScopedSqlError,
  SAVE_ROW_LIMIT,
  SAVE_TIMEOUT_MS,
} from './sql-scope.js';
import { writeAuditLogSafe } from './utils/audit.js';

export class DerivedSignalError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

/** `mets_by_hour` → `derived_mets_by_hour`; already-prefixed names are kept. */
export function derivedSignalName(name) {
  const raw = String(name || '').trim().toLowerCase();
  let base;
  try {
    base = validateIdent(raw);
  } catch {
    throw new DerivedSignalError('Name must be lowercase letters, digits and underscores, such as mets_by_hour');
  }
  const full = base.startsWith('derived_') ? base : `derived_${base}`;
  if (full === 'derived_' || full.length > 60) throw new DerivedSignalError('Choose a shorter signal name');
  return full;
}

function columnsOf(row) {
  const c = row?.columns;
  if (Array.isArray(c)) return c;
  if (typeof c === 'string') {
    try { return JSON.parse(c); } catch { return []; }
  }
  return [];
}

/**
 * Save a recorded agent query as a derived signal.
 * @returns {{ signal, dataset_id, physical_schema, physical_table, rows, sources }}
 */
export async function saveQueryAsSignal({
  user, projectId, queryId, name, subjectColumn, timeColumn, valueColumns, description, req,
}) {
  const q = (await query(
    `SELECT id, project_id, dataset_id, user_id, sql, generated_by, model, columns
       FROM w4h.agent_queries WHERE id::text = $1 AND project_id = $2::uuid`,
    [String(queryId || ''), String(projectId)]
  )).rows[0];
  if (!q || !q.dataset_id) throw new DerivedSignalError('Query not found in this project', 404);

  const datasetId = q.dataset_id;
  const access = await assertCanIngestDataset(user, datasetId);
  if (!access.ok) throw new DerivedSignalError(access.error || 'You cannot add data to this dataset', access.status || 403);

  const signal = derivedSignalName(name);
  const values = (Array.isArray(valueColumns) ? valueColumns : []).map(String).filter(Boolean);
  if (!subjectColumn || !values.length) throw new DerivedSignalError('Choose a subject column and at least one value column');
  const known = columnsOf(q).map((c) => c.name);
  const wanted = [subjectColumn, ...(timeColumn ? [timeColumn] : []), ...values];
  const missing = wanted.filter((c) => !known.includes(c));
  if (missing.length) throw new DerivedSignalError(`Not columns of that query: ${missing.join(', ')}`);
  if (new Set(wanted).size !== wanted.length) throw new DerivedSignalError('A column can have only one role');

  // Never overwrite an imported signal (D-04); re-saving a derived one replaces it.
  const existing = (await query(
    `SELECT name, mapping_json, physical_schema, physical_table FROM w4h.tables WHERE dataset_id = $1 AND name = $2`,
    [datasetId, signal]
  )).rows[0];
  const existingMapping = typeof existing?.mapping_json === 'string' ? JSON.parse(existing.mapping_json) : existing?.mapping_json;
  if (existing && !existingMapping?.derived) {
    throw new DerivedSignalError(`“${signal}” is an imported signal; choose another name`, 409);
  }

  let result;
  try {
    result = await runScopedQuery({
      projectId, datasetId, sql: q.sql, limit: SAVE_ROW_LIMIT, timeoutMs: SAVE_TIMEOUT_MS,
    });
  } catch (e) {
    if (e instanceof ScopedSqlError) throw new DerivedSignalError(e.message, e.status);
    throw e;
  }
  if (result.truncated) {
    throw new DerivedSignalError(`The result has more than ${SAVE_ROW_LIMIT.toLocaleString('en-US')} rows; aggregate it first`);
  }
  if (!result.rows.length) throw new DerivedSignalError('The query returned no rows; nothing to save');

  const keep = new Set(wanted);
  const columns = result.columns
    .filter((c) => keep.has(c.name))
    .map((c) => ({ name: validateIdent(c.name), type: c.type || 'text' }));
  const rows = result.rows.map((r) => {
    const o = {};
    for (const c of columns) {
      const v = r[c.name];
      o[c.name] = v instanceof Date ? v.toISOString() : v;
    }
    return o;
  });
  const sources = await sourceRelations({ projectId, datasetId, sql: q.sql });

  // A re-save may change the columns: drop the old derived table first.
  const schema = datasetSchemaName(datasetId);
  if (existing) {
    await query(`DROP TABLE IF EXISTS ${quoteIdent(existing.physical_schema || schema)}.${quoteIdent(existing.physical_table || signal)}`);
  }

  const savedAt = new Date().toISOString();
  const mapping = {
    signal_type: signal,
    subject: subjectColumn,
    ...(timeColumn ? { time: timeColumn } : {}),
    values,
    derived: {
      kind: 'query',
      query_id: q.id,
      sql: q.sql,
      sources,
      generated_by: q.generated_by || 'ai',
      model: q.model || null,
      saved_by: user?.id ?? null,
      saved_at: savedAt,
      project_id: String(projectId),
      row_count: rows.length,
    },
  };

  const out = await importCsvBatch(user, datasetId, {
    signal,
    mode: 'replace',
    columns,
    rows,
    mapping,
    description: description ? String(description).slice(0, 500) : `Derived from a saved query (${savedAt.slice(0, 10)})`,
    source_name: q.generated_by === 'user' ? 'Saved query' : 'AI-drafted query',
  });
  if (!out.ok) throw new DerivedSignalError(out.error || 'Could not save the signal', out.status || 500);

  if (req) {
    writeAuditLogSafe(req, {
      action: 'dataset.derived.save',
      resourceType: 'dataset',
      resourceId: datasetId,
      details: {
        signal, query_id: q.id, project_id: String(projectId), rows: rows.length,
        sources, generated_by: q.generated_by || 'ai', replaced: !!existing,
      },
    });
  }
  return {
    signal,
    dataset_id: datasetId,
    physical_schema: out.physical_schema,
    physical_table: out.physical_table,
    rows: rows.length,
    sources,
    replaced: !!existing,
  };
}
