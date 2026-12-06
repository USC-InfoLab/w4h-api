/**
 * Row counts for catalog table lists. Uses Postgres estimates; COUNT(*) only when the estimate is 0.
 */

import { query } from '../db.js';
import { quoteIdent } from './sql-ident.js';

async function estimatedRows(schema, table) {
  const res = await query(
    `SELECT GREATEST(COALESCE(s.n_live_tup, NULLIF(c.reltuples, -1), 0), 0)::bigint AS n
       FROM pg_class c
       JOIN pg_namespace n ON n.oid = c.relnamespace
       LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
      WHERE n.nspname = $1 AND c.relname = $2
      LIMIT 1`,
    [schema, table]
  );
  return Number(res.rows[0]?.n || 0);
}

async function exactCount(schema, table) {
  const res = await query(
    `SELECT COUNT(*)::bigint AS n FROM ${quoteIdent(schema)}.${quoteIdent(table)}`
  );
  return Number(res.rows[0]?.n || 0);
}

export async function attachTableRowCounts(tables, datasetId) {
  if (!tables?.length) return tables || [];
  const listed = await query(
    `SELECT name, physical_schema, physical_table
       FROM w4h.tables
      WHERE dataset_id = $1`,
    [datasetId]
  );
  const byName = Object.fromEntries(
    listed.rows.map((row) => [row.name, { schema: row.physical_schema, table: row.physical_table }])
  );
  const out = [];
  for (const t of tables) {
    const phys = byName[t.name];
    if (!phys?.schema || !phys?.table) {
      out.push({ ...t, estimated_rows: 0, rows_approx: false });
      continue;
    }
    let n = 0;
    let approx = true;
    try {
      n = await estimatedRows(phys.schema, phys.table);
      if (n === 0) {
        n = await exactCount(phys.schema, phys.table);
        approx = false;
      }
    } catch {
      n = 0;
      approx = false;
    }
    out.push({ ...t, estimated_rows: n, rows_approx: approx });
  }
  return out;
}
