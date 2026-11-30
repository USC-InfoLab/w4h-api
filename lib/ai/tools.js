/**
 * Agent tools (ADR-034 §2–§7), MCP-shaped: name, description, JSON input schema, class, handler.
 *
 * Every handler runs as the signed-in user with the same checks as the screens, and returns
 *   { model }     what the model may see (aggregates, metadata, never row values or subject ids)
 *   { ui }        what the chat shows (steps, tables, confirm cards)
 *   { summary }   one line for the step list
 * Classes: read | aggregate | propose (needs the user's click) | query (scoped SQL, §5).
 */
import { query } from '../../db.js';
import { listContributions } from '../contributions.js';
import { listDatasetSignals, assertCanViewDataset } from '../sql-contribution-engine.js';
import { listProjectAnalyses, isValidAnalysisKey } from '../project-analyses.js';
import { canManageProject, canReadProject } from '../project-access.js';
import { runScopedQuery, ScopedSqlError } from '../sql-scope.js';
import { validateIdent } from '../sql-ident.js';
import { redactPhi } from './phi.js';
import { writeAuditLogSafe } from '../utils/audit.js';

const K = 5;
const suppress = (n) => (n == null ? null : Number(n) < K && Number(n) > 0 ? '<5' : Number(n));

export class ToolError extends Error {}

async function requireProject(ctx) {
  if (!ctx.projectId) throw new ToolError('Open a project first; this tool works inside a project.');
  if (!(await canReadProject(ctx.projectId, ctx.user))) throw new ToolError('You are not a participant of this project.');
}

/** Dataset must be linked to the current project and readable by the user. */
async function requireDataset(ctx, datasetId) {
  await requireProject(ctx);
  const id = String(datasetId || ctx.datasetId || '').trim();
  if (!id) throw new ToolError('Say which dataset (dataset_id from get_project_overview).');
  const linked = await query(
    `SELECT 1 FROM w4h.project_datasets WHERE project_id = $1::uuid AND dataset_id = $2`,
    [ctx.projectId, id]
  );
  if (!linked.rowCount) throw new ToolError(`Dataset ${id} is not linked to this project.`);
  const view = await assertCanViewDataset(ctx.user, id);
  if (!view.ok) throw new ToolError(view.error || 'No access to that dataset.');
  return id;
}

function summaryOf(raw) {
  if (!raw) return {};
  if (typeof raw === 'string') {
    try {
      return JSON.parse(raw);
    } catch {
      return {};
    }
  }
  return raw;
}

// ---------------------------------------------------------------------------
// read / aggregate
// ---------------------------------------------------------------------------

async function getProjectOverview(ctx) {
  await requireProject(ctx);
  const p = (await query(
    `SELECT name, description, irb_protocol_id, irb_expiry_date FROM w4h.projects WHERE id = $1::uuid`,
    [ctx.projectId]
  )).rows[0];
  const ds = (await query(
    `SELECT d.id, d.name, d.read_only, d.subject_count, d.date_start, d.date_end, d.summary,
            (SELECT count(*)::int FROM w4h.tables t WHERE t.dataset_id = d.id) AS tables
     FROM w4h.project_datasets pd JOIN w4h.datasets d ON d.id = pd.dataset_id
     WHERE pd.project_id = $1::uuid ORDER BY d.name`,
    [ctx.projectId]
  )).rows;
  const model = {
    project: {
      name: p?.name,
      description: p?.description || null,
      irb_protocol_recorded: !!p?.irb_protocol_id,
      irb_expiry_date: p?.irb_expiry_date || null,
    },
    can_manage: await canManageProject(ctx.projectId, ctx.user),
    datasets: ds.map((d) => ({
      dataset_id: d.id,
      name: d.name,
      read_only: !!d.read_only,
      signal_tables: d.tables,
      loaded: d.tables > 0,
      subjects: suppress(d.subject_count),
      date_range: d.date_start ? `${String(d.date_start).slice(0, 10)}..${String(d.date_end || '').slice(0, 10)}` : null,
    })),
  };
  return { model, summary: `Looked at the project (${ds.length} dataset${ds.length === 1 ? '' : 's'})` };
}

async function listSignals(ctx, { dataset_id }) {
  const id = await requireDataset(ctx, dataset_id);
  const { signals } = await listDatasetSignals(id);
  const derived = new Map((await query(
    `SELECT name, mapping_json FROM w4h.tables WHERE dataset_id = $1`,
    [id]
  )).rows.map((r) => [r.name, !!summaryOf(r.mapping_json).derived]));
  return {
    model: {
      dataset_id: id,
      note: 'Use `table` as the table name in run_query (the dataset schema is on the search path).',
      signals: signals.map((s) => ({
        signal: s.name,
        signal_type: s.signal_type,
        table: s.physical_table,
        subject_column: s.subject,
        time_column: s.time,
        value_columns: s.values,
        columns: s.columns,
        interval_minutes: s.interval_minutes,
        derived: derived.get(s.name) || false,
      })),
    },
    summary: `Listed ${signals.length} signal${signals.length === 1 ? '' : 's'}`,
  };
}

async function getDatasetSummary(ctx, { dataset_id }) {
  const id = await requireDataset(ctx, dataset_id);
  const d = (await query(
    `SELECT name, subject_count, date_start, date_end, summary, summary_updated_at FROM w4h.datasets WHERE id = $1`,
    [id]
  )).rows[0];
  const s = summaryOf(d?.summary);
  const wear = s.wear_compliance || null;
  const mets = s.mets_summary || null;
  const model = {
    dataset_id: id,
    name: d?.name,
    subjects: suppress(d?.subject_count),
    date_range: d?.date_start ? `${String(d.date_start).slice(0, 10)}..${String(d.date_end || '').slice(0, 10)}` : null,
    summary_updated_at: d?.summary_updated_at || null,
    // Cohort-level only (ADR-025 §3a): per-subject arrays are dropped.
    wear_compliance: wear ? {
      subjects_total: suppress(wear.subjects_total),
      subjects_compliant: suppress(wear.subjects_compliant),
      compliance_pct: wear.compliance_pct ?? null,
      median_daily_wear_pct: wear.median_daily_wear_pct ?? null,
      protocol: wear.protocol || null,
      computed_at: wear.computed_at || null,
    } : null,
    mets_summary: mets ? Object.fromEntries(Object.entries(mets).filter(([k, v]) => !Array.isArray(v) && k !== 'subjects')) : null,
  };
  return { model, summary: `Read the summary of ${d?.name || id}` };
}

async function listAnalyses(ctx, { dataset_id }) {
  await requireProject(ctx);
  const id = dataset_id ? await requireDataset(ctx, dataset_id) : (ctx.datasetId || null);
  const { items, available } = await listProjectAnalyses(ctx.projectId, id);
  const slim = (a) => ({ key: a.key, title: a.title, role: a.role, readiness: a.readiness?.label, produces: a.produces || undefined, runs_in_app: a.runs_in_app || undefined });
  return {
    model: { dataset_id: id, added: items.map(slim), available: available.map(slim) },
    summary: `Checked ${items.length} added and ${available.length} available analyses`,
  };
}

async function listCatalog(ctx, { query: q }) {
  const rows = await listContributions({ q: q || '' });
  return {
    model: rows.slice(0, 40).map((c) => ({
      slug: c.slug, title: c.title, kinds: c.kinds?.length ? c.kinds : [c.kind], language: c.language,
      summary: String(c.summary || '').slice(0, 200), runnable: !!c.runnable, version: c.version || null,
    })),
    summary: `Searched the catalog${q ? ` for “${String(q).slice(0, 40)}”` : ''}`,
  };
}

async function searchHelp(ctx, { query: q }) {
  const term = String(q || '').trim().slice(0, 100);
  if (!term) throw new ToolError('Give a search phrase.');
  const like = `%${term.replace(/[%_]/g, (m) => `\\${m}`)}%`;
  const docs = (await query(
    `SELECT slug, title, description, md FROM w4h.docs
     WHERE COALESCE(hidden, false) = false AND (title ILIKE $1 OR description ILIKE $1 OR md ILIKE $1)
     ORDER BY (title ILIKE $1) DESC, sort_order NULLS LAST LIMIT 6`,
    [like]
  )).rows;
  let pages = [];
  if (ctx.projectId && (await canReadProject(ctx.projectId, ctx.user))) {
    pages = (await query(
      `SELECT slug, title, md FROM w4h.project_pages WHERE project_id = $1::uuid AND (title ILIKE $2 OR md ILIKE $2)
       ORDER BY (title ILIKE $2) DESC, updated_at DESC LIMIT 4`,
      [ctx.projectId, like]
    )).rows;
  }
  const snippet = (md) => {
    const text = String(md || '').replace(/[#*`>|]/g, ' ').replace(/\s+/g, ' ');
    const i = text.toLowerCase().indexOf(term.toLowerCase());
    return text.slice(Math.max(0, i - 80), Math.max(0, i - 80) + 260).trim();
  };
  return {
    model: [
      ...docs.map((d) => ({ kind: 'help', title: d.title, link: `/docs/${d.slug}`, excerpt: snippet(d.md || d.description) })),
      ...pages.map((p) => ({ kind: 'project_page', title: p.title, link: `/projects/${ctx.projectId}/pages/${p.slug}`, excerpt: snippet(p.md) })),
    ],
    summary: `Searched Help for “${term.slice(0, 40)}”`,
  };
}

// ---------------------------------------------------------------------------
// query (scoped SQL, ADR-034 §5)
// ---------------------------------------------------------------------------

function numericSummary(columns, rows) {
  if (rows.length < K) return null;
  const out = {};
  for (const c of columns) {
    const vals = rows.map((r) => Number(r[c.name])).filter((v) => Number.isFinite(v) && r0(c));
    if (vals.length < K) continue;
    const sum = vals.reduce((a, b) => a + b, 0);
    out[c.name] = { n: vals.length, mean: +(sum / vals.length).toFixed(4), min: Math.min(...vals), max: Math.max(...vals) };
  }
  return Object.keys(out).length ? out : null;
}
const r0 = (c) => ['double precision', 'numeric', 'integer', 'bigint'].includes(c.type);

async function runQuery(ctx, { dataset_id, sql, purpose }) {
  const id = await requireDataset(ctx, dataset_id);
  let result;
  try {
    result = await runScopedQuery({ projectId: ctx.projectId, datasetId: id, sql });
  } catch (e) {
    if (e instanceof ScopedSqlError) throw new ToolError(e.message);
    throw e;
  }
  const saved = (await query(
    `INSERT INTO w4h.agent_queries (project_id, dataset_id, user_id, sql, purpose, generated_by, model, columns, row_count, duration_ms)
     VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10) RETURNING id`,
    [ctx.projectId, id, ctx.user.id, result.sql, purpose ? String(purpose).slice(0, 300) : null,
      ctx.generatedBy || 'ai', ctx.model || null, JSON.stringify(result.columns), result.row_count, result.duration_ms]
  )).rows[0];
  if (ctx.req) {
    writeAuditLogSafe(ctx.req, {
      action: 'ai.query',
      resourceType: 'dataset',
      resourceId: id,
      details: { query_id: saved.id, project_id: String(ctx.projectId), row_count: result.row_count, generated_by: ctx.generatedBy || 'ai' },
    });
  }
  return {
    // Values go to the screen only. The model sees the shape and cohort-level numbers.
    model: {
      query_id: saved.id,
      columns: result.columns,
      row_count: result.row_count,
      truncated: result.truncated,
      numeric_summary: numericSummary(result.columns, result.rows),
      note: 'The user sees the rows in a table. You do not; describe the result from this summary.',
    },
    ui: {
      kind: 'table',
      query_id: saved.id,
      dataset_id: id,
      sql: result.sql,
      purpose: purpose || null,
      columns: result.columns,
      rows: result.rows.slice(0, 1000),
      truncated: result.truncated,
      duration_ms: result.duration_ms,
    },
    summary: `Ran a query (${result.row_count}${result.truncated ? '+' : ''} rows)`,
  };
}

// ---------------------------------------------------------------------------
// propose (confirmed by the user in the chat; executed by the normal endpoints)
// ---------------------------------------------------------------------------

async function proposeAddAnalysis(ctx, { key, dataset_id }) {
  await requireProject(ctx);
  if (!(await canManageProject(ctx.projectId, ctx.user))) throw new ToolError('Only a project Admin can add analyses; suggest it to them instead.');
  if (!isValidAnalysisKey(key)) throw new ToolError('Unknown analysis key.');
  const { available, items } = await listProjectAnalyses(ctx.projectId, dataset_id || ctx.datasetId || null);
  if (items.some((i) => i.key === key)) throw new ToolError('That analysis is already on the Analytics tab.');
  const a = available.find((x) => x.key === key);
  if (!a) throw new ToolError('No such analysis in the catalog.');
  return {
    model: { proposed: true, note: 'Shown to the user to confirm. Do not say it was added until they confirm.' },
    ui: { kind: 'proposal', action: 'add_analysis', title: `Add “${a.title}” to the Analytics tab`, key, project_id: String(ctx.projectId) },
    summary: `Proposed adding ${a.title}`,
  };
}

async function proposeRunAnalysis(ctx, { slug, dataset_id }) {
  const id = await requireDataset(ctx, dataset_id);
  const c = (await listContributions()).find((x) => x.slug === slug);
  if (!c || !c.runnable || ![c.kind, ...(c.kinds || [])].includes('sql')) throw new ToolError('Only catalogued SQL analyses that run in the app can be proposed here.');
  return {
    model: { proposed: true, note: 'Shown to the user to confirm. It runs only after they confirm; it may write a derived signal.' },
    ui: { kind: 'proposal', action: 'run_analysis', title: `Run “${c.title}” on this dataset`, slug, dataset_id: id },
    summary: `Proposed running ${c.title}`,
  };
}

async function proposeSaveReportDraft(ctx, { title, markdown }) {
  await requireProject(ctx);
  const t = String(title || '').trim().slice(0, 200);
  const md = String(markdown || '').slice(0, 60000);
  if (!t || !md.trim()) throw new ToolError('Give a title and the page text.');
  if (redactPhi(md) !== md || redactPhi(t) !== t) throw new ToolError('The draft contains something that looks like an identifier; remove it first.');
  return {
    model: { proposed: true, note: 'Shown to the user to confirm.' },
    ui: { kind: 'proposal', action: 'save_page', title: `Save “${t}” as a project page`, page_title: t, markdown: md, project_id: String(ctx.projectId) },
    summary: 'Proposed saving a project page',
  };
}

async function proposeNavigation(ctx, { path, label }) {
  const p = String(path || '');
  if (!/^\/[A-Za-z0-9/_\-.:?=&%]*$/.test(p) || p.startsWith('//')) throw new ToolError('Use an in-app path such as /contributions or /docs/quick-start.');
  return {
    model: { proposed: true },
    ui: { kind: 'link', path: p, label: String(label || p).slice(0, 80) },
    summary: `Suggested opening ${p.slice(0, 40)}`,
  };
}

async function proposeSaveAsSignal(ctx, { query_id, name, subject_column, time_column, value_columns, description }) {
  await requireProject(ctx);
  const q = (await query(
    `SELECT id, dataset_id, columns, user_id FROM w4h.agent_queries WHERE id::text = $1 AND project_id = $2::uuid`,
    [String(query_id || ''), ctx.projectId]
  )).rows[0];
  if (!q || q.user_id !== ctx.user.id) throw new ToolError('Unknown query_id; run the query first.');
  let signal;
  try {
    signal = validateIdent(String(name || '').toLowerCase());
  } catch {
    throw new ToolError('name must be lowercase letters, digits and underscores, such as mets_by_hour');
  }
  const cols = (summaryOf(q.columns) || []).map((c) => c.name);
  const need = [subject_column, ...(time_column ? [time_column] : []), ...(value_columns || [])];
  const missing = need.filter((c) => !cols.includes(c));
  if (!subject_column || !(value_columns || []).length) throw new ToolError('Give subject_column and at least one value column.');
  if (missing.length) throw new ToolError(`Not columns of that query: ${missing.join(', ')}`);
  return {
    model: { proposed: true, note: 'Shown to the user to confirm; W4H re-runs the query and saves it as a derived signal.' },
    ui: {
      kind: 'proposal',
      action: 'save_signal',
      title: `Save the query result as signal “${signal}”`,
      query_id: q.id,
      dataset_id: q.dataset_id,
      project_id: String(ctx.projectId),
      name: signal,
      subject_column,
      time_column: time_column || null,
      value_columns,
      description: description ? String(description).slice(0, 500) : null,
    },
    summary: `Proposed saving a derived signal ${signal}`,
  };
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

const ds = { dataset_id: { type: 'string', description: 'dataset_id from get_project_overview' } };

export const TOOLS = [
  { name: 'get_project_overview', class: 'read', handler: getProjectOverview,
    description: 'The current project: name, IRB info recorded or not, and its datasets (dataset_id, loaded, subjects, dates). Start here.',
    input_schema: { type: 'object', properties: {} } },
  { name: 'list_dataset_signals', class: 'read', handler: listSignals,
    description: 'Signals in a dataset with their table names, subject/time/value columns and cadence. Read before writing SQL.',
    input_schema: { type: 'object', properties: ds, required: ['dataset_id'] } },
  { name: 'get_dataset_summary', class: 'aggregate', handler: getDatasetSummary,
    description: 'Cohort-level summary of a dataset: subjects, date range, wear compliance and METs summaries if computed.',
    input_schema: { type: 'object', properties: ds, required: ['dataset_id'] } },
  { name: 'list_project_analyses', class: 'read', handler: listAnalyses,
    description: 'Analyses on the project Analytics tab and those that could be added, with readiness for a dataset.',
    input_schema: { type: 'object', properties: ds } },
  { name: 'list_contributions', class: 'read', handler: listCatalog,
    description: 'Search the contributions catalog (importers, SQL analyses, notebooks, extensions).',
    input_schema: { type: 'object', properties: { query: { type: 'string' } } } },
  { name: 'search_help', class: 'read', handler: searchHelp,
    description: 'Search W4H Help and this project’s pages. Returns titles, links and excerpts to cite.',
    input_schema: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
  { name: 'run_query', class: 'query', handler: runQuery,
    description: 'Run one read-only SELECT on a dataset of this project (PostgreSQL). Use table names from list_dataset_signals. The user sees the rows; you get columns, row count and numeric summaries. Aggregate where you can.',
    input_schema: { type: 'object', properties: { ...ds, sql: { type: 'string' }, purpose: { type: 'string', description: 'One line: what this query answers' } }, required: ['dataset_id', 'sql'] } },
  { name: 'propose_add_analysis', class: 'propose', handler: proposeAddAnalysis,
    description: 'Propose adding a catalog analysis to the Analytics tab. The user confirms.',
    input_schema: { type: 'object', properties: { key: { type: 'string' }, ...ds }, required: ['key'] } },
  { name: 'propose_run_analysis', class: 'propose', handler: proposeRunAnalysis,
    description: 'Propose running a catalogued SQL analysis (for example compute METs) on a dataset. The user confirms.',
    input_schema: { type: 'object', properties: { slug: { type: 'string' }, ...ds }, required: ['slug', 'dataset_id'] } },
  { name: 'propose_save_as_signal', class: 'propose', handler: proposeSaveAsSignal,
    description: 'Propose saving a query result (query_id from run_query) as a new derived signal in the dataset, like METs. The user confirms; originals are never overwritten.',
    input_schema: { type: 'object', properties: {
      query_id: { type: 'string' }, name: { type: 'string', description: 'lowercase_signal_name' },
      subject_column: { type: 'string' }, time_column: { type: 'string' },
      value_columns: { type: 'array', items: { type: 'string' } }, description: { type: 'string' },
    }, required: ['query_id', 'name', 'subject_column', 'value_columns'] } },
  { name: 'propose_save_report_draft', class: 'propose', handler: proposeSaveReportDraft,
    description: 'Propose saving a write-up (Markdown) as a project page. No identifiers. The user confirms.',
    input_schema: { type: 'object', properties: { title: { type: 'string' }, markdown: { type: 'string' } }, required: ['title', 'markdown'] } },
  { name: 'propose_navigation', class: 'propose', handler: proposeNavigation,
    description: 'Give the user a link to a W4H screen (for example /contributions or /docs/connect-redcap).',
    input_schema: { type: 'object', properties: { path: { type: 'string' }, label: { type: 'string' } }, required: ['path'] } },
];

const BY_NAME = new Map(TOOLS.map((t) => [t.name, t]));

/** Tools offered for a context: project tools only inside a project. */
export function toolsFor(ctx) {
  const inProject = !!ctx.projectId;
  return TOOLS.filter((t) => inProject || ['list_contributions', 'search_help', 'propose_navigation'].includes(t.name));
}

/** Run one tool call; never throws. Model-facing output is checked for identifiers. */
export async function executeTool(name, input, ctx) {
  const tool = BY_NAME.get(name);
  const started = Date.now();
  if (!tool || !toolsFor(ctx).includes(tool)) {
    return { ok: false, name, model: { error: `Unknown tool ${name}` }, summary: `Unknown tool ${name}`, ms: 0 };
  }
  try {
    const out = await tool.handler(ctx, input && typeof input === 'object' ? input : {});
    let modelText = JSON.stringify(out.model ?? null);
    const redacted = redactPhi(modelText);
    let withheld = false;
    if (redacted !== modelText) {
      modelText = JSON.stringify({ error: 'Result withheld: it contained something that looks like an identifier.' });
      withheld = true;
    }
    return { ok: !withheld, name, class: tool.class, modelText, ui: out.ui || null, summary: withheld ? `${out.summary} (withheld from the AI)` : out.summary, ms: Date.now() - started };
  } catch (e) {
    const msg = e instanceof ToolError ? e.message : 'The tool failed.';
    if (!(e instanceof ToolError)) console.error(`agent tool ${name}:`, e.message);
    return { ok: false, name, class: tool.class, modelText: JSON.stringify({ error: msg }), ui: null, summary: msg, ms: Date.now() - started };
  }
}
