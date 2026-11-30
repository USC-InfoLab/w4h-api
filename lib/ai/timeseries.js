/**
 * Time-series tools (ADR-034 §5a): typed operations on mapped signals that compile to one
 * checked SELECT and run through the scoped read-only role like any `run_query`. The model
 * names a signal, a value and parameters; it does not write the bucketing, joins or windows.
 *
 * Builders are pure: (bound signal(s), options) → SQL string. Every identifier comes from the
 * signal's mapping (quoted); every literal is validated here (dates, integers, enums).
 */
import { quoteIdent, validateIdent } from '../sql-ident.js';
import { aggSql } from '../viz-queries.js';

export class TsError extends Error {}

export const TS_AGGS = ['avg', 'min', 'max', 'sum', 'count', 'median'];
const NAMED = { '1m': 60, '5m': 300, '10m': 600, '15m': 900, '30m': 1800, '1h': 3600, '6h': 21600, '12h': 43200, '1d': 86400, '1w': 604800 };

/** '15m', '1h', '1d' or a number of minutes → seconds (1 minute to 4 weeks). */
export function intervalSeconds(raw, fallback = '1h') {
  const v = raw == null || raw === '' ? fallback : raw;
  let s = NAMED[String(v).toLowerCase()];
  if (!s && /^\d+$/.test(String(v))) s = Number(v) * 60;
  if (!s || s < 60 || s > 4 * 604800) throw new TsError(`interval must be one of ${Object.keys(NAMED).join(', ')} or minutes`);
  return s;
}

function agg(raw) {
  const a = String(raw || 'avg').toLowerCase();
  if (!TS_AGGS.includes(a)) throw new TsError(`agg must be one of ${TS_AGGS.join(', ')}`);
  return a;
}

function day(raw, what) {
  if (raw == null || raw === '') return null;
  const s = String(raw).trim();
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s) || Number.isNaN(Date.parse(`${s}T00:00:00Z`))) throw new TsError(`${what} must be a date like 2026-01-31`);
  return s;
}

function intIn(raw, lo, hi, fallback, what) {
  const n = raw == null || raw === '' ? fallback : Number(raw);
  if (!Number.isInteger(n) || n < lo || n > hi) throw new TsError(`${what} must be a whole number from ${lo} to ${hi}`);
  return n;
}

function requireTimeSeries(b, label = 'signal') {
  if (!b) throw new TsError(`Unknown ${label}; use a signal name from list_dataset_signals`);
  if (!b.hasTime || !b.subjectCol) throw new TsError(`${b.name} needs a subject and a time column for this`);
}

function numericValue(b, name) {
  const wanted = String(name || '').trim();
  const col = wanted
    ? b.valueColumns.find((c) => c.name === wanted)
    : b.valueColumns.find((c) => c.role === 'numeric');
  if (!col) throw new TsError(`${wanted || 'A numeric value'} is not a value of ${b.name}; values: ${b.valueColumns.map((c) => c.name).join(', ') || 'none'}`);
  if (col.role !== 'numeric') throw new TsError(`${col.name} is not numeric`);
  return col.name;
}

/** Output column names: lowercase identifiers, unique. */
function outName(...parts) {
  const raw = parts.filter(Boolean).join('_').toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 55);
  return validateIdent(/^[a-z_]/.test(raw) ? raw : `v_${raw}`);
}

const bucketOf = (ts, seconds) => `(to_timestamp(floor(extract(epoch FROM ${ts}) / ${seconds}) * ${seconds}) AT TIME ZONE 'UTC')`;

function windowWhere(b, start, end) {
  const w = [`${b.tsExpr} IS NOT NULL`];
  if (start) w.push(`${b.tsExpr} >= DATE '${start}'`);
  if (end) w.push(`${b.tsExpr} < DATE '${end}' + 1`);
  return w.join(' AND ');
}

function dates(opts) {
  const start = day(opts.start, 'start');
  const end = day(opts.end, 'end');
  if (start && end && start > end) throw new TsError('start is after end');
  return { start, end };
}

/** One signal value per subject and time bucket. */
function resampleCte(b, value, a, seconds, start, end) {
  const v = `t.${quoteIdent(value)}::double precision`;
  return `SELECT t.${b.subjectCol}::text AS subject, ${bucketOf(b.tsExpr, seconds)} AS bucket,
       ${aggSql(a, v)}::double precision AS v, count(t.${quoteIdent(value)})::bigint AS n
  FROM ${b.rel} t
 WHERE ${windowWhere(b, start, end)} AND t.${quoteIdent(value)} IS NOT NULL
 GROUP BY 1, 2`;
}

export function buildResample(b, opts = {}) {
  requireTimeSeries(b);
  const value = numericValue(b, opts.value);
  const a = agg(opts.agg);
  const seconds = intervalSeconds(opts.interval, '1h');
  const { start, end } = dates(opts);
  const col = outName(value, a);
  const sql = `WITH r AS (
${resampleCte(b, value, a, seconds, start, end)}
)
SELECT subject, bucket, v AS ${quoteIdent(col)}, n AS samples FROM r ORDER BY subject, bucket`;
  return { sql, columns: { subject: 'subject', time: 'bucket', values: [col] }, chart: { type: 'line', x: 'bucket', group: 'subject', y: [col] }, purpose: `${a} ${value} of ${b.name} per ${opts.interval || '1h'}` };
}

export function buildAlign(signals, opts = {}) {
  if (!Array.isArray(signals) || signals.length < 2 || signals.length > 4) throw new TsError('Give 2 to 4 signals to align');
  const seconds = intervalSeconds(opts.interval, '1h');
  const { start, end } = dates(opts);
  const keepAll = opts.keep_all === true;
  const names = new Set();
  const parts = signals.map(({ bound, value, agg: ag }, i) => {
    requireTimeSeries(bound);
    const v = numericValue(bound, value);
    const a = agg(ag);
    let col = outName(bound.name, v === bound.name ? null : v, a === 'avg' ? null : a);
    while (names.has(col)) col = outName(col, String(i));
    names.add(col);
    return { cte: `s${i}`, sql: resampleCte(bound, v, a, seconds, start, end), col };
  });
  const join = keepAll ? 'FULL JOIN' : 'JOIN';
  const from = parts.map((p, i) => (i === 0 ? p.cte : `${join} ${p.cte} USING (subject, bucket)`)).join('\n  ');
  const sql = `WITH ${parts.map((p) => `${p.cte} AS (\n${p.sql}\n)`).join(',\n')}
SELECT subject, bucket, ${parts.map((p) => `${p.cte}.v AS ${quoteIdent(p.col)}`).join(', ')}
  FROM ${from}
 ORDER BY subject, bucket`;
  const cols = parts.map((p) => p.col);
  return { sql, columns: { subject: 'subject', time: 'bucket', values: cols }, chart: { type: 'line', x: 'bucket', group: 'subject', y: cols }, purpose: `${cols.join(' + ')} aligned per ${opts.interval || '1h'}` };
}

/** Per subject: days with data, and days with at least min_hours hours that have samples (a wear proxy). */
export function buildCoverage(b, opts = {}) {
  requireTimeSeries(b);
  const minHours = intIn(opts.min_hours, 1, 24, 10, 'min_hours');
  const { start, end } = dates(opts);
  const sql = `WITH h AS (
SELECT t.${b.subjectCol}::text AS subject, date_trunc('hour', ${b.tsExpr}) AS hr
  FROM ${b.rel} t
 WHERE ${windowWhere(b, start, end)}
 GROUP BY 1, 2
), d AS (
SELECT subject, hr::date AS day, count(*)::int AS hours FROM h GROUP BY 1, 2
)
SELECT subject,
       min(day) AS first_day,
       max(day) AS last_day,
       (max(day) - min(day) + 1) AS span_days,
       count(*)::int AS days_with_data,
       count(*) FILTER (WHERE hours >= ${minHours})::int AS valid_days,
       round(100.0 * count(*) FILTER (WHERE hours >= ${minHours}) / (max(day) - min(day) + 1), 1)::double precision AS pct_valid_days,
       round(avg(hours), 1)::double precision AS mean_hours_per_day
  FROM d
 GROUP BY subject
 ORDER BY subject`;
  return { sql, columns: { subject: 'subject', time: null, values: ['span_days', 'days_with_data', 'valid_days', 'pct_valid_days', 'mean_hours_per_day'] }, chart: null, purpose: `Coverage of ${b.name}: days with ≥${minHours} h of data` };
}

/** Rolling statistic over a time window (gaps count as gaps, not zeros). */
export function buildRolling(b, opts = {}) {
  requireTimeSeries(b);
  const value = numericValue(b, opts.value);
  const a = agg(opts.agg);
  const seconds = intervalSeconds(opts.interval, '1d');
  const windowN = intIn(opts.window, 2, 366, 7, 'window');
  const stat = String(opts.stat || 'avg').toLowerCase();
  if (!['avg', 'min', 'max', 'sum'].includes(stat)) throw new TsError('stat must be avg, min, max or sum');
  const { start, end } = dates(opts);
  const base = outName(value, a);
  const rolled = outName(base, 'rolling', stat, String(windowN));
  const frame = `PARTITION BY subject ORDER BY bucket RANGE BETWEEN INTERVAL '${(windowN - 1) * seconds} seconds' PRECEDING AND CURRENT ROW`;
  const sql = `WITH r AS (
${resampleCte(b, value, a, seconds, start, end)}
)
SELECT subject, bucket, v AS ${quoteIdent(base)},
       ${stat}(v) OVER w AS ${quoteIdent(rolled)},
       count(v) OVER w AS buckets_in_window
  FROM r
WINDOW w AS (${frame})
 ORDER BY subject, bucket`;
  return { sql, columns: { subject: 'subject', time: 'bucket', values: [base, rolled] }, chart: { type: 'line', x: 'bucket', group: 'subject', y: [rolled] }, purpose: `${windowN}-bucket rolling ${stat} of ${a} ${value} (${b.name})` };
}

const SPLITS = ['date', 'weekday_weekend', 'day_night'];

/** Per subject: the value in two periods and the difference (second minus first). */
export function buildComparePeriods(b, opts = {}) {
  requireTimeSeries(b);
  const value = numericValue(b, opts.value);
  const a = agg(opts.agg);
  const split = String(opts.split || 'date');
  if (!SPLITS.includes(split)) throw new TsError(`split must be one of ${SPLITS.join(', ')}`);
  const { start, end } = dates(opts);
  let caseSql;
  let labels;
  if (split === 'date') {
    const at = day(opts.date, 'date');
    if (!at) throw new TsError('Give the date that separates the periods');
    caseSql = `${b.tsExpr} >= DATE '${at}'`;
    labels = ['before', 'after'];
  } else if (split === 'weekday_weekend') {
    caseSql = `extract(isodow FROM ${b.tsExpr}) IN (6, 7)`;
    labels = ['weekday', 'weekend'];
  } else {
    caseSql = `extract(hour FROM ${b.tsExpr}) NOT BETWEEN 7 AND 22`;
    labels = ['day', 'night'];
  }
  const v = `t.${quoteIdent(value)}::double precision`;
  const [c0, c1] = labels.map((l) => outName(l, value));
  const second = `(${caseSql})`;
  const sql = `SELECT t.${b.subjectCol}::text AS subject,
       ${aggSql(a, v)} FILTER (WHERE NOT ${second}) AS ${quoteIdent(c0)},
       ${aggSql(a, v)} FILTER (WHERE ${second}) AS ${quoteIdent(c1)},
       count(*) FILTER (WHERE NOT ${second})::bigint AS ${quoteIdent(`n_${labels[0]}`)},
       count(*) FILTER (WHERE ${second})::bigint AS ${quoteIdent(`n_${labels[1]}`)},
       (${aggSql(a, v)} FILTER (WHERE ${second}) - ${aggSql(a, v)} FILTER (WHERE NOT ${second}))::double precision AS difference
  FROM ${b.rel} t
 WHERE ${windowWhere(b, start, end)} AND t.${quoteIdent(value)} IS NOT NULL
 GROUP BY 1
 ORDER BY 1`;
  return { sql, columns: { subject: 'subject', time: null, values: [c0, c1, 'difference'] }, chart: null, purpose: `${a} ${value} (${b.name}): ${labels[1]} minus ${labels[0]}` };
}
