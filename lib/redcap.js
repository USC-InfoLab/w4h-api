/**
 * REDCap connection (ADR-033, amends ADR-009): any REDCap instance, per W4H project.
 *
 * A project Admin stores the REDCap API URL and their own API token (encrypted under
 * TOKEN_SECRET, never returned). W4H reads the data dictionary — field names, types and
 * identifier flags, never values — the Admin maps fields, and **Sync now** copies the mapped
 * data into the target dataset as GeoMTS tables:
 *
 *   subjects            one row per record: id (the wearable's subject id when mapped, else
 *                       record_id), record_id, start_date, end_date, arm, chosen attributes
 *   redcap_<instrument> dated rows: id, record_id, ts, chosen values, event / repeat instance
 *
 * Each sync replaces those tables (REDCap stays the source of truth). Fields REDCap marks as
 * identifiers are refused. Dates are imported as recorded (no shifting) so they line up with
 * wearable timestamps. Write-back to REDCap is phase 2 (ADR-033 §6).
 */
import dns from 'dns/promises';
import net from 'net';
import { query } from '../db.js';
import { importCsvBatch, datasetSchemaName } from './ingest-csv.js';
import { validateIdent, quoteIdent } from './sql-ident.js';
import { encryptUserApiKey as encryptSecret, decryptUserApiKey as decryptSecret } from './utils/apiKeyCrypto.js';

const TOKEN_RE = /^[A-F0-9]{32}$/i;
const TIMEOUT_MS = 60_000;
const MAX_INSTRUMENTS = 20;
const MAX_ATTRIBUTES = 40;

export class RedcapError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

// ---------------------------------------------------------------------------
// URL and network guard
// ---------------------------------------------------------------------------

/** REDCap API endpoint: https, ending in /api/. Normalised with a trailing slash. */
export function normalizeApiUrl(raw) {
  let u;
  try {
    u = new URL(String(raw || '').trim());
  } catch {
    throw new RedcapError('Enter the REDCap API address, for example https://redcap.example.edu/api/');
  }
  const allowHttp = process.env.W4H_REDCAP_ALLOW_HTTP === '1';
  if (u.protocol !== 'https:' && !(allowHttp && u.protocol === 'http:')) {
    throw new RedcapError('The REDCap address must start with https://');
  }
  if (u.username || u.password || u.search || u.hash) {
    throw new RedcapError('The REDCap address must not contain a user, query or fragment');
  }
  let p = u.pathname.replace(/\/+$/, '');
  if (!/\/api$/i.test(p)) p = `${p}/api`;
  u.pathname = `${p}/`;
  return u.toString();
}

function isPrivateAddress(ip) {
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split('.').map(Number);
    return a === 10 || a === 127 || a === 0 || (a === 169 && b === 254)
      || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127);
  }
  const v = ip.toLowerCase();
  return v === '::1' || v === '::' || v.startsWith('fc') || v.startsWith('fd') || v.startsWith('fe80')
    || v.startsWith('::ffff:') && isPrivateAddress(v.slice(7));
}

/**
 * The API server calls this URL on an Admin's behalf, so refuse internal addresses (the
 * database, cloud metadata). An on-campus REDCap on a private network can be allowed with
 * W4H_REDCAP_ALLOW_PRIVATE=1.
 */
async function assertPublicHost(apiUrl) {
  if (process.env.W4H_REDCAP_ALLOW_PRIVATE === '1') return;
  const host = new URL(apiUrl).hostname.replace(/^\[|\]$/g, '');
  const addrs = net.isIP(host) ? [{ address: host }] : await dns.lookup(host, { all: true }).catch(() => []);
  if (!addrs.length) throw new RedcapError(`Cannot find ${host}. Check the address, or your network or VPN.`);
  if (addrs.some((a) => isPrivateAddress(a.address))) {
    throw new RedcapError(`${host} is a private network address. An administrator can allow it with W4H_REDCAP_ALLOW_PRIVATE=1.`);
  }
}

// ---------------------------------------------------------------------------
// REDCap API client
// ---------------------------------------------------------------------------

/** POST one REDCap API call. Fields are form-encoded the way REDCap expects (`fields[0]=…`). */
export async function redcapCall(apiUrl, token, content, extra = {}) {
  await assertPublicHost(apiUrl);
  const body = new URLSearchParams({ token, content, format: 'json', returnFormat: 'json' });
  for (const [k, v] of Object.entries(extra)) {
    if (Array.isArray(v)) v.forEach((item, i) => body.append(`${k}[${i}]`, String(item)));
    else if (v != null) body.append(k, String(v));
  }
  let res;
  try {
    res = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded', accept: 'application/json' },
      body,
      redirect: 'error',
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch (e) {
    throw new RedcapError(`Could not reach REDCap (${e.name === 'TimeoutError' ? 'timed out' : e.cause?.code || e.message})`, 502);
  }
  const text = await res.text();
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    data = null;
  }
  if (!res.ok || (data && !Array.isArray(data) && data.error)) {
    const msg = data?.error ? String(data.error).slice(0, 300) : `REDCap answered ${res.status}`;
    // 401/403 from REDCap: bad token or missing API rights.
    throw new RedcapError(`REDCap: ${msg}`, res.status === 401 || res.status === 403 ? 400 : 502);
  }
  return data ?? text;
}

export function assertToken(token) {
  const t = String(token || '').trim();
  if (!TOKEN_RE.test(t)) throw new RedcapError('A REDCap API token is 32 letters and digits (0–9, A–F)');
  return t.toUpperCase();
}

/** Check a URL + token and describe the REDCap project. */
export async function describeProject(apiUrl, token) {
  const info = await redcapCall(apiUrl, token, 'project');
  const version = await redcapCall(apiUrl, token, 'version').catch(() => null);
  return {
    project_id: info?.project_id != null ? String(info.project_id) : null,
    title: info?.project_title ? String(info.project_title).slice(0, 300) : null,
    is_longitudinal: Number(info?.is_longitudinal) === 1,
    has_repeating: Number(info?.has_repeating_instruments_or_events) === 1,
    redcap_version: typeof version === 'string' ? version.trim().slice(0, 40) : null,
  };
}

const NUMERIC_VALIDATIONS = new Set(['number', 'integer', 'number_1dp', 'number_2dp', 'number_3dp', 'number_4dp', 'number_comma_decimal']);

/** W4H column type for a REDCap field: numbers stay numeric, dates stay dates, the rest is text. */
export function fieldKind(f) {
  const v = String(f.text_validation_type_or_show_slider_number || '').toLowerCase();
  if (f.field_type === 'calc' || f.field_type === 'slider' || NUMERIC_VALIDATIONS.has(v)) return 'double precision';
  if (/^date_(ymd|mdy|dmy)$/.test(v)) return 'date';
  if (/^datetime/.test(v)) return 'timestamp';
  return 'text';
}

/**
 * The data dictionary as W4H needs it: fields (name, label, instrument, type, identifier)
 * and instruments. Values are never read here, so this is safe to show and to give the AI.
 */
export async function readDictionary(apiUrl, token) {
  const meta = await redcapCall(apiUrl, token, 'metadata');
  if (!Array.isArray(meta) || !meta.length) throw new RedcapError('The REDCap project has no fields', 400);
  const fields = meta
    .filter((f) => f.field_type !== 'descriptive')
    .map((f) => ({
      name: String(f.field_name),
      label: String(f.field_label || '').replace(/<[^>]*>/g, '').slice(0, 200),
      instrument: String(f.form_name || ''),
      redcap_type: String(f.field_type || ''),
      validation: String(f.text_validation_type_or_show_slider_number || '') || null,
      kind: fieldKind(f),
      identifier: String(f.identifier || '').toLowerCase() === 'y',
    }));
  const instruments = [...new Set(fields.map((f) => f.instrument))].map((name) => ({
    name,
    fields: fields.filter((f) => f.instrument === name).map((f) => f.name),
  }));
  return { record_id_field: fields[0].name, fields, instruments };
}

// ---------------------------------------------------------------------------
// Mapping validation
// ---------------------------------------------------------------------------

/**
 * Check a mapping against the dictionary. Refuses unknown fields and identifier fields.
 * mapping = {
 *   wearable_id_field?,                   // REDCap field holding the wearable's subject id
 *   start_field?, end_field?, arm_field?, // enrollment window and arm/group
 *   attributes?: [field],                 // extra subject columns (age, sex, BMI…)
 *   instruments?: [{ instrument, time_field, values: [field] }]
 * }
 */
export function validateMapping(mapping, dict) {
  const byName = new Map(dict.fields.map((f) => [f.name, f]));
  const m = mapping && typeof mapping === 'object' ? mapping : {};
  const used = [];
  const field = (name, label, { kinds } = {}) => {
    if (name == null || name === '') return null;
    const f = byName.get(String(name));
    if (!f) throw new RedcapError(`${label}: REDCap has no field "${name}"`);
    if (f.identifier) throw new RedcapError(`${label}: "${f.name}" is marked as an identifier in REDCap and is never imported`);
    if (kinds && !kinds.includes(f.kind)) throw new RedcapError(`${label}: "${f.name}" must be a ${kinds.join(' or ')} field`);
    used.push(f.name);
    return f.name;
  };
  const out = {
    wearable_id_field: field(m.wearable_id_field, 'Wearable subject id'),
    start_field: field(m.start_field, 'Enrollment start', { kinds: ['date', 'timestamp'] }),
    end_field: field(m.end_field, 'Enrollment end', { kinds: ['date', 'timestamp'] }),
    arm_field: field(m.arm_field, 'Arm or group'),
    attributes: [],
    instruments: [],
  };
  const attrs = Array.isArray(m.attributes) ? m.attributes : [];
  if (attrs.length > MAX_ATTRIBUTES) throw new RedcapError(`At most ${MAX_ATTRIBUTES} subject attributes`);
  out.attributes = [...new Set(attrs.map((a) => field(a, 'Subject attribute')))];

  const insts = Array.isArray(m.instruments) ? m.instruments : [];
  if (insts.length > MAX_INSTRUMENTS) throw new RedcapError(`At most ${MAX_INSTRUMENTS} instruments`);
  for (const i of insts) {
    const name = String(i?.instrument || '');
    if (!dict.instruments.some((x) => x.name === name)) throw new RedcapError(`REDCap has no instrument "${name}"`);
    const time = field(i.time_field, `${name}: date or time`, { kinds: ['date', 'timestamp'] });
    if (!time) throw new RedcapError(`${name}: choose the field that dates each entry`);
    const values = [...new Set((Array.isArray(i.values) ? i.values : []).map((v) => field(v, `${name}: value`)))];
    if (!values.length) throw new RedcapError(`${name}: choose at least one value to import`);
    out.instruments.push({ instrument: name, time_field: time, values });
  }
  if (!out.attributes.length && !out.instruments.length && !out.start_field && !out.arm_field && !out.wearable_id_field) {
    throw new RedcapError('Choose at least one thing to import');
  }
  return out;
}

// ---------------------------------------------------------------------------
// Records → W4H tables
// ---------------------------------------------------------------------------

const blank = (v) => v === undefined || v === null || String(v).trim() === '';

// Columns W4H adds itself; a REDCap field with one of these names becomes `redcap_<name>`.
const RESERVED = new Set(['id', 'record_id', 'start_date', 'end_date', 'arm', 'ts', 'redcap_event', 'redcap_instance']);
export function columnFor(field) {
  const name = validateIdent(field);
  return RESERVED.has(name) ? validateIdent(`redcap_${name}`) : name;
}

/** Subject id shared with the wearable data: the mapped wearable id when set, else record_id. */
function subjectIdOf(row, recordField, mapping, wearableIds) {
  if (mapping.wearable_id_field) return wearableIds.get(String(row[recordField])) || null;
  return String(row[recordField]);
}

/** Pure transform, tested on its own: flat REDCap rows → table payloads for importCsvBatch. */
export function buildTables(records, dict, mapping) {
  const rf = dict.record_id_field;
  const kindOf = new Map(dict.fields.map((f) => [f.name, f.kind]));
  const isBase = (r) => blank(r.redcap_repeat_instrument);

  // Roster: first non-blank value per record across non-repeating rows (all events).
  const rosterFields = [mapping.wearable_id_field, mapping.start_field, mapping.end_field, mapping.arm_field, ...mapping.attributes].filter(Boolean);
  const roster = new Map();
  for (const r of records) {
    const id = String(r[rf] ?? '');
    if (!id) continue;
    if (!roster.has(id)) roster.set(id, { record_id: id });
    if (!isBase(r)) continue;
    const row = roster.get(id);
    for (const f of rosterFields) if (blank(row[f]) && !blank(r[f])) row[f] = r[f];
  }
  const wearableIds = new Map();
  if (mapping.wearable_id_field) {
    for (const [id, row] of roster) if (!blank(row[mapping.wearable_id_field])) wearableIds.set(id, String(row[mapping.wearable_id_field]).trim());
  }

  const tables = [];
  const unlinked = mapping.wearable_id_field ? [...roster.keys()].filter((id) => !wearableIds.has(id)).length : 0;

  if (rosterFields.length) {
    const columns = [
      { name: 'id', type: 'text', description: mapping.wearable_id_field ? `Wearable subject id (REDCap ${mapping.wearable_id_field})` : 'REDCap record id' },
      { name: 'record_id', type: 'text', description: `REDCap ${rf}` },
    ];
    if (mapping.start_field) columns.push({ name: 'start_date', type: kindOf.get(mapping.start_field) === 'timestamp' ? 'timestamp' : 'date', description: `Enrollment start (REDCap ${mapping.start_field})` });
    if (mapping.end_field) columns.push({ name: 'end_date', type: kindOf.get(mapping.end_field) === 'timestamp' ? 'timestamp' : 'date', description: `Enrollment end (REDCap ${mapping.end_field})` });
    if (mapping.arm_field) columns.push({ name: 'arm', type: 'text', description: `Arm or group (REDCap ${mapping.arm_field})` });
    for (const a of mapping.attributes) columns.push({ name: columnFor(a), type: kindOf.get(a) || 'text', description: `REDCap ${a}` });
    const rows = [];
    for (const [rid, r] of roster) {
      const id = mapping.wearable_id_field ? wearableIds.get(rid) : rid;
      if (!id) continue;
      const out = { id, record_id: rid };
      if (mapping.start_field) out.start_date = r[mapping.start_field] ?? null;
      if (mapping.end_field) out.end_date = r[mapping.end_field] ?? null;
      if (mapping.arm_field) out.arm = r[mapping.arm_field] ?? null;
      for (const a of mapping.attributes) out[columnFor(a)] = r[a] ?? null;
      rows.push(out);
    }
    tables.push({
      signal: 'subjects',
      description: 'Study subjects from REDCap: enrollment window, arm and chosen attributes',
      columns,
      rows,
      mapping: { signal_type: 'subjects', subject: 'id', time: null, values: mapping.attributes.map(validateIdent), source: 'redcap' },
    });
  }

  for (const inst of mapping.instruments) {
    const signal = validateIdent(`redcap_${inst.instrument}`.slice(0, 60));
    const timeType = kindOf.get(inst.time_field) === 'timestamp' ? 'timestamp' : 'date';
    const columns = [
      { name: 'id', type: 'text', description: 'Subject id shared with the wearable data' },
      { name: 'record_id', type: 'text', description: `REDCap ${rf}` },
      { name: 'ts', type: timeType, description: `REDCap ${inst.time_field}` },
      { name: 'redcap_event', type: 'text', description: 'REDCap event (longitudinal projects)' },
      { name: 'redcap_instance', type: 'integer', description: 'REDCap repeat instance' },
      ...inst.values.map((v) => ({ name: columnFor(v), type: kindOf.get(v) || 'text', description: `REDCap ${v}` })),
    ];
    const rows = [];
    for (const r of records) {
      const rep = r.redcap_repeat_instrument;
      if (!blank(rep) && rep !== inst.instrument) continue;
      if (blank(r[inst.time_field])) continue;
      const id = subjectIdOf(r, rf, mapping, wearableIds);
      if (!id) continue;
      const out = {
        id,
        record_id: String(r[rf]),
        ts: r[inst.time_field],
        redcap_event: blank(r.redcap_event_name) ? null : r.redcap_event_name,
        redcap_instance: blank(r.redcap_repeat_instance) ? null : r.redcap_repeat_instance,
      };
      let any = false;
      for (const v of inst.values) {
        out[columnFor(v)] = blank(r[v]) ? null : r[v];
        if (!blank(r[v])) any = true;
      }
      if (any) rows.push(out);
    }
    tables.push({
      signal,
      description: `REDCap instrument ${inst.instrument}`,
      columns,
      rows,
      mapping: { signal_type: signal, subject: 'id', time: 'ts', values: inst.values.map(validateIdent), source: 'redcap' },
    });
  }
  return { tables, records: roster.size, unlinked };
}

function exportFieldsFor(dict, mapping) {
  return [...new Set([
    dict.record_id_field,
    mapping.wearable_id_field, mapping.start_field, mapping.end_field, mapping.arm_field,
    ...mapping.attributes,
    ...mapping.instruments.flatMap((i) => [i.time_field, ...i.values]),
  ].filter(Boolean))];
}

// ---------------------------------------------------------------------------
// Connections (w4h.redcap_connections)
// ---------------------------------------------------------------------------

const PUBLIC_COLS = `c.id, c.project_id, c.dataset_id, c.label, c.api_url, c.redcap_project_id, c.redcap_title,
  c.redcap_version, c.is_longitudinal, c.mapping, c.last_sync_at, c.last_sync_status, c.last_sync_detail,
  c.created_at, u.email AS created_by_email`;

function present(row) {
  if (!row) return null;
  let host = null;
  try {
    host = new URL(row.api_url).host;
  } catch {
    host = null;
  }
  return { ...row, redcap_host: host, has_token: true };
}

export async function listConnections(projectId) {
  const r = await query(
    `SELECT ${PUBLIC_COLS} FROM w4h.redcap_connections c LEFT JOIN w4h.users u ON u.id = c.created_by
     WHERE c.project_id = $1::uuid ORDER BY c.created_at`,
    [projectId]
  );
  return r.rows.map(present);
}

export async function getConnection(projectId, connectionId, { withToken = false } = {}) {
  const r = await query(
    `SELECT ${PUBLIC_COLS}${withToken ? ', c.token_enc' : ''} FROM w4h.redcap_connections c
     LEFT JOIN w4h.users u ON u.id = c.created_by
     WHERE c.project_id = $1::uuid AND c.id::text = $2`,
    [projectId, String(connectionId)]
  );
  const row = r.rows[0];
  if (!row) return null;
  if (withToken) {
    const token = decryptSecret(row.token_enc);
    delete row.token_enc;
    if (!token) throw new RedcapError('The stored REDCap token cannot be read on this installation. Connect again.', 409);
    return { ...present(row), token };
  }
  return present(row);
}

/** Test URL + token against REDCap, then store the connection (token encrypted). */
export async function createConnection(projectId, { apiUrl, token, label, datasetId }, userId) {
  const url = normalizeApiUrl(apiUrl);
  const tok = assertToken(token);
  const info = await describeProject(url, tok);
  const r = await query(
    `INSERT INTO w4h.redcap_connections
       (project_id, dataset_id, label, api_url, token_enc, redcap_project_id, redcap_title, redcap_version, is_longitudinal, created_by)
     VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING id`,
    [projectId, datasetId || null, String(label || info.title || 'REDCap').slice(0, 120), url, encryptSecret(tok),
      info.project_id, info.title, info.redcap_version, info.is_longitudinal, userId || null]
  );
  return getConnection(projectId, r.rows[0].id);
}

export async function deleteConnection(projectId, connectionId) {
  const r = await query(`DELETE FROM w4h.redcap_connections WHERE project_id = $1::uuid AND id::text = $2`, [projectId, String(connectionId)]);
  return r.rowCount > 0;
}

export async function saveMapping(projectId, connectionId, { datasetId, mapping }) {
  const conn = await getConnection(projectId, connectionId, { withToken: true });
  if (!conn) throw new RedcapError('REDCap connection not found', 404);
  const dict = await readDictionary(conn.api_url, conn.token);
  const clean = validateMapping(mapping, dict);
  await query(
    `UPDATE w4h.redcap_connections SET mapping = $3::jsonb, dataset_id = $4, updated_at = now()
     WHERE project_id = $1::uuid AND id::text = $2`,
    [projectId, String(connectionId), JSON.stringify(clean), datasetId]
  );
  return clean;
}

/**
 * Sync now: export only the mapped fields, build the tables and replace them in the dataset.
 * `user` must be able to ingest into the dataset (checked by importCsvBatch on every table).
 */
export async function syncConnection(projectId, connectionId, user) {
  const conn = await getConnection(projectId, connectionId, { withToken: true });
  if (!conn) throw new RedcapError('REDCap connection not found', 404);
  if (!conn.dataset_id || !conn.mapping) throw new RedcapError('Choose a dataset and map fields before syncing');
  const started = Date.now();
  const setStatus = (status, detail) => query(
    `UPDATE w4h.redcap_connections SET last_sync_at = now(), last_sync_status = $3, last_sync_detail = $4::jsonb
     WHERE project_id = $1::uuid AND id::text = $2`,
    [projectId, String(connectionId), status, JSON.stringify(detail)]
  );
  try {
    const dict = await readDictionary(conn.api_url, conn.token);
    // Re-check against the current dictionary: a field may have been renamed or flagged since.
    const mapping = validateMapping(conn.mapping, dict);
    const records = await redcapCall(conn.api_url, conn.token, 'record', {
      type: 'flat',
      rawOrLabel: 'raw',
      rawOrLabelHeaders: 'raw',
      exportCheckboxLabel: 'false',
      exportSurveyFields: 'false',
      exportDataAccessGroups: 'false',
      fields: exportFieldsFor(dict, mapping),
    });
    if (!Array.isArray(records)) throw new RedcapError('REDCap returned no records', 502);
    const built = buildTables(records, dict, mapping);
    const counts = {};
    for (const t of built.tables) {
      const res = await importCsvBatch(user, conn.dataset_id, {
        signal: t.signal,
        mode: 'replace',
        columns: t.columns,
        rows: t.rows,
        mapping: t.mapping,
        description: t.description,
        source_name: 'REDCap',
        source_url: null,
        provenance: {
          source: 'redcap',
          redcap_host: conn.redcap_host,
          redcap_project_id: conn.redcap_project_id,
          synced_at: new Date().toISOString(),
        },
      });
      if (!res.ok) throw new RedcapError(res.error || 'Import failed', res.status || 400);
      if (!t.rows.length) {
        // Nothing in REDCap now: importCsvBatch skips empty batches, so clear the old copy here.
        const qualified = `${quoteIdent(datasetSchemaName(conn.dataset_id))}.${quoteIdent(t.signal)}`;
        const exists = await query('SELECT to_regclass($1) IS NOT NULL AS ok', [qualified]);
        if (exists.rows[0]?.ok) await query(`TRUNCATE TABLE ${qualified}`);
      }
      counts[t.signal] = res.inserted;
    }
    const detail = { records: built.records, unlinked: built.unlinked, tables: counts, duration_ms: Date.now() - started };
    await setStatus('succeeded', detail);
    return { ok: true, ...detail };
  } catch (e) {
    await setStatus('failed', { error: String(e.message || e).slice(0, 300), duration_ms: Date.now() - started }).catch(() => {});
    throw e;
  }
}
