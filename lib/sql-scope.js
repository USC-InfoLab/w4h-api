/**
 * Scoped SQL (ADR-034 §5): user- or AI-written SELECT never runs with the API's privileges.
 *
 * Each project gets a database role `w4h_q_<hash>` (NOLOGIN) that can read only the
 * schemas of datasets linked to that project. A query runs inside a READ ONLY transaction,
 * `SET LOCAL ROLE` to that role, with a statement timeout and `search_path` on the chosen
 * dataset's schema, and is wrapped in a row limit. The checker below is a second line of
 * defence; the role and the read-only transaction are the real one.
 */
import crypto from 'crypto';
import { getPool, query } from '../db.js';
import { datasetSchemaName } from './ingest-csv.js';
import { quoteIdent } from './sql-ident.js';
import { hiddenTablesForProject } from './signal-provenance.js';

export const DISPLAY_ROW_LIMIT = 1000;
export const SAVE_ROW_LIMIT = 1_000_000;
const STATEMENT_TIMEOUT_MS = 15_000;
const SAVE_TIMEOUT_MS = 120_000;

export class ScopedSqlError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

export function projectRoleName(projectId) {
  const h = crypto.createHash('sha256').update(String(projectId)).digest('hex').slice(0, 20);
  return `w4h_q_${h}`;
}

// ---------------------------------------------------------------------------
// Checker (defence in depth)
// ---------------------------------------------------------------------------

/** Remove comments and string/identifier literals, so keywords inside them don't count. */
function stripLiterals(sql) {
  return sql
    .replace(/--[^\n]*/g, ' ')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\$([A-Za-z_]*)\$[\s\S]*?\$\1\$/g, "''")
    .replace(/'(?:[^']|'')*'/g, "''")
    .replace(/"(?:[^"]|"")*"/g, '"x"');
}

// Statements that change data or settings. (READ ONLY + the role block them anyway.)
const FORBIDDEN = [
  'insert', 'update', 'delete', 'merge', 'into', 'create', 'drop', 'alter', 'grant', 'revoke',
  'truncate', 'copy', 'call', 'do', 'set', 'reset', 'lock', 'execute', 'prepare', 'listen', 'notify',
  'vacuum', 'refresh', 'security', 'begin', 'commit', 'rollback', 'savepoint',
];
const FORBIDDEN_FUNCS = /\b(pg_sleep|pg_read_file|pg_read_binary_file|pg_ls_dir|pg_stat_file|lo_\w+|dblink\w*|set_config|pg_terminate_backend|pg_cancel_backend|pg_reload_conf|txid_\w+|pg_advisory\w*|current_setting|query_to_xml\w*|table_to_xml\w*|cursor_to_xml\w*)\s*\(/i;

/** Accept one SELECT/WITH statement. Returns the statement without a trailing semicolon. */
export function checkSelect(raw) {
  const sql = String(raw || '').trim().replace(/;\s*$/, '');
  if (!sql) throw new ScopedSqlError('Write a SELECT query');
  if (sql.length > 20000) throw new ScopedSqlError('The query is too long');
  const bare = stripLiterals(sql);
  if (bare.includes(';')) throw new ScopedSqlError('Only one statement at a time');
  if (!/^\s*(select|with)\b/i.test(bare)) throw new ScopedSqlError('Only SELECT queries (or WITH … SELECT) are allowed');
  const words = new Set((bare.toLowerCase().match(/[a-z_]+/g) || []));
  const bad = FORBIDDEN.find((w) => words.has(w));
  if (bad) throw new ScopedSqlError(`“${bad.toUpperCase()}” is not allowed in a query`);
  if (FORBIDDEN_FUNCS.test(bare)) throw new ScopedSqlError('That function is not allowed in a query');
  if (/\bw4h\s*\.|\bpg_authid\b|\bpg_shadow\b|\bpg_user_mapping/i.test(bare)) {
    throw new ScopedSqlError('Queries can read only the project’s datasets');
  }
  return sql;
}

// ---------------------------------------------------------------------------
// Role and grants
// ---------------------------------------------------------------------------

/** Schemas of datasets linked to the project that exist in the database. */
async function linkedSchemas(projectId) {
  const r = await query(
    `SELECT pd.dataset_id FROM w4h.project_datasets pd WHERE pd.project_id = $1::uuid`,
    [projectId]
  );
  const wanted = r.rows.map((x) => datasetSchemaName(x.dataset_id));
  if (!wanted.length) return [];
  const e = await query(`SELECT nspname FROM pg_namespace WHERE nspname = ANY($1::text[])`, [wanted]);
  return e.rows.map((x) => x.nspname);
}

/**
 * Create the project's role if needed and make its grants match the project's dataset links:
 * USAGE + SELECT on linked dataset schemas, nothing else. Idempotent; run before each query so
 * newly imported tables and unlinked datasets are reflected.
 */
export async function syncProjectRole(projectId) {
  const role = projectRoleName(projectId);
  const q = quoteIdent(role);
  const exists = await query(`SELECT 1 FROM pg_roles WHERE rolname = $1`, [role]);
  if (!exists.rowCount) {
    try {
      await query(`CREATE ROLE ${q} NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION`);
    } catch (e) {
      if (e.code === '42501' || /permission denied/i.test(String(e.message))) {
        throw new ScopedSqlError('This installation’s database user cannot create roles, so the SQL agent is off. See ADR-034 §5.', 503);
      }
      if (e.code !== '42710' && !/already exists/i.test(String(e.message))) throw e;
    }
  }
  // The API's own user must be able to SET ROLE to it.
  await query(`GRANT ${q} TO CURRENT_USER`).catch(() => {});

  const schemas = await linkedSchemas(projectId);
  const granted = await query(
    `SELECT nspname FROM pg_namespace
     WHERE nspname LIKE 'ds\\_%' AND has_schema_privilege($1, oid, 'USAGE')`,
    [role]
  );
  for (const row of granted.rows) {
    if (!schemas.includes(row.nspname)) {
      const s = quoteIdent(row.nspname);
      await query(`REVOKE ALL ON ALL TABLES IN SCHEMA ${s} FROM ${q}`);
      await query(`REVOKE ALL ON SCHEMA ${s} FROM ${q}`);
    }
  }
  for (const name of schemas) {
    const s = quoteIdent(name);
    await query(`GRANT USAGE ON SCHEMA ${s} TO ${q}`);
    await query(`GRANT SELECT ON ALL TABLES IN SCHEMA ${s} TO ${q}`);
  }
  // ADR-035: another project's project-only signals stay unreadable until shared.
  for (const [schema, table] of await hiddenTablesForProject(projectId)) {
    await query(`REVOKE ALL ON TABLE ${quoteIdent(schema)}.${quoteIdent(table)} FROM ${q}`).catch(() => {});
  }
  return { role, schemas };
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

const PG_TYPES = { 16: 'boolean', 20: 'bigint', 21: 'integer', 23: 'integer', 700: 'double precision', 701: 'double precision', 1700: 'numeric', 1082: 'date', 1114: 'timestamp', 1184: 'timestamp', 25: 'text', 1043: 'text' };

function inferType(values) {
  const v = values.find((x) => x !== null && x !== undefined);
  if (v === undefined) return 'text';
  if (typeof v === 'boolean') return 'boolean';
  if (typeof v === 'number') return Number.isInteger(v) && values.every((x) => x == null || Number.isInteger(x)) ? 'bigint' : 'double precision';
  if (v instanceof Date) return 'timestamp';
  const s = String(v);
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return 'date';
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/.test(s)) return 'timestamp';
  if (/^-?\d+(\.\d+)?(e[+-]?\d+)?$/i.test(s) && values.every((x) => x == null || /^-?\d+(\.\d+)?(e[+-]?\d+)?$/i.test(String(x)))) return 'double precision';
  return 'text';
}

const pad = (n, w = 2) => String(n).padStart(w, '0');
function wallClock(d, dateOnly) {
  const day = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  if (dateOnly) return day;
  const ms = d.getMilliseconds() ? `.${pad(d.getMilliseconds(), 3)}` : '';
  return `${day}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}${ms}`;
}

/**
 * Run one checked SELECT as the project's role on the dataset's schema.
 * Returns { columns: [{name, type}], rows, row_count, truncated, duration_ms }.
 */
export async function runScopedQuery({ projectId, datasetId, sql, limit = DISPLAY_ROW_LIMIT, timeoutMs = STATEMENT_TIMEOUT_MS }) {
  const checked = checkSelect(sql);
  const linked = await query(
    `SELECT 1 FROM w4h.project_datasets WHERE project_id = $1::uuid AND dataset_id = $2`,
    [projectId, String(datasetId)]
  );
  if (!linked.rowCount) throw new ScopedSqlError('That dataset is not linked to this project', 403);
  const { role } = await syncProjectRole(projectId);
  const schema = datasetSchemaName(datasetId);
  const pool = getPool();
  if (!pool) throw new ScopedSqlError('Database not configured', 503);
  const started = Date.now();
  const client = await pool.connect();
  try {
    await client.query('BEGIN READ ONLY');
    await client.query(`SET LOCAL statement_timeout = ${Math.trunc(timeoutMs)}`);
    await client.query(`SET LOCAL idle_in_transaction_session_timeout = ${Math.trunc(timeoutMs + 5000)}`);
    await client.query(`SET LOCAL search_path = ${quoteIdent(schema)}, pg_catalog`);
    await client.query(`SET LOCAL ROLE ${quoteIdent(role)}`);
    const n = Math.max(1, Math.min(Number(limit) || DISPLAY_ROW_LIMIT, SAVE_ROW_LIMIT));
    const result = await client.query(`SELECT * FROM (${checked}\n) AS w4h_q LIMIT ${n + 1}`);
    await client.query('ROLLBACK');
    const rows = result.rows || [];
    const truncated = rows.length > n;
    if (truncated) rows.length = n;
    const names = result.fields?.length ? result.fields.map((f) => f.name) : Object.keys(rows[0] || {});
    // Naive timestamps and dates come back as wall-clock text, as recorded: node-pg would
    // read them in the API server's time zone and shift them.
    (result.fields || []).forEach((f) => {
      if (f.dataTypeID !== 1114 && f.dataTypeID !== 1082) return;
      for (const r of rows) {
        if (r[f.name] instanceof Date) r[f.name] = wallClock(r[f.name], f.dataTypeID === 1082);
      }
    });
    const columns = names.map((name, i) => ({
      name,
      type: PG_TYPES[result.fields?.[i]?.dataTypeID] || inferType(rows.map((r) => r[name])),
    }));
    return { columns, rows, row_count: rows.length, truncated, duration_ms: Date.now() - started, sql: checked };
  } catch (e) {
    await client.query('ROLLBACK').catch(() => {});
    if (e instanceof ScopedSqlError) throw e;
    const msg = String(e.cause?.message || e.message || e).replace(/^Query failed:\s*/, '').split('\nSQL:')[0];
    if (/statement timeout|canceling statement/i.test(msg)) throw new ScopedSqlError('The query took too long (time limit reached)', 400);
    if (/permission denied/i.test(msg)) throw new ScopedSqlError('The query tried to read something outside this project’s datasets', 403);
    throw new ScopedSqlError(`The database rejected the query: ${msg.slice(0, 300)}`, 400);
  } finally {
    client.release();
  }
}

/** Relations a checked query reads, from the plan (for provenance). Runs under the same scope. */
export async function sourceRelations({ projectId, datasetId, sql }) {
  const checked = checkSelect(sql);
  const { role } = await syncProjectRole(projectId);
  const client = await getPool().connect();
  try {
    await client.query('BEGIN READ ONLY');
    await client.query(`SET LOCAL statement_timeout = ${STATEMENT_TIMEOUT_MS}`);
    await client.query(`SET LOCAL search_path = ${quoteIdent(datasetSchemaName(datasetId))}, pg_catalog`);
    await client.query(`SET LOCAL ROLE ${quoteIdent(role)}`);
    const r = await client.query(`EXPLAIN (VERBOSE, FORMAT JSON) ${checked}`);
    await client.query('ROLLBACK');
    const plan = r.rows?.[0]?.['QUERY PLAN'] ?? r.rows?.[0];
    const out = new Set();
    const walk = (node) => {
      if (!node || typeof node !== 'object') return;
      if (node['Relation Name']) out.add(`${node.Schema || ''}.${node['Relation Name']}`);
      for (const v of Object.values(node)) if (Array.isArray(v) || typeof v === 'object') walk(v);
    };
    walk(typeof plan === 'string' ? JSON.parse(plan) : plan);
    return [...out].sort();
  } catch {
    await client.query('ROLLBACK').catch(() => {});
    return [];
  } finally {
    client.release();
  }
}

export { SAVE_TIMEOUT_MS };
