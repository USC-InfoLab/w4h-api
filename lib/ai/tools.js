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
import { isTeamAdminOnTeam, isTeamMemberOnTeam } from '../utils/user.js';
import { inspectModuleFiles, listTeamModules } from '../team-modules.js';
import { runScopedQuery, ScopedSqlError } from '../sql-scope.js';
import { validateIdent } from '../sql-ident.js';
import { redactPhi } from './phi.js';
import { listMeasures, reviewedProducers, resolveMeasure, ProvenanceError } from '../signal-provenance.js';
import { bindSignalFor, runViz } from '../viz-queries.js';
import {
  TsError, buildResample, buildAlign, buildCoverage, buildRolling, buildComparePeriods,
} from './timeseries.js';
import { writeAuditLogSafe } from '../utils/audit.js';
import { listModuleDraft, readModuleFile, writeModuleFile } from './module-draft.js';
import { startActivpalImporter } from './activpal-starter.js';
import { startContribution } from './contribution-starter.js';

const K = 5;
const suppress = (n) => (n == null ? null : Number(n) < K && Number(n) > 0 ? '<5' : Number(n));

export class ToolError extends Error {}

function wrapDraft(fn) {
  return async (ctx, input) => {
    try {
      return await fn(ctx, input);
    } catch (e) {
      throw new ToolError(e.message || 'Prototype file failed.');
    }
  };
}

async function requireTeam(ctx) {
  let teamId = ctx.teamId;
  if (!teamId && ctx.projectId) {
    const r = await query(`SELECT team_id::text AS team_id FROM w4h.projects WHERE id = $1`, [ctx.projectId]);
    teamId = r.rows[0]?.team_id;
  }
  if (!teamId) throw new ToolError('Open a project or pick a team first.');
  if (!(await isTeamMemberOnTeam(ctx.user.id, teamId, ctx.user.role))) {
    throw new ToolError('You are not a member of this team.');
  }
  return String(teamId);
}

async function listTeamSqlModules(ctx) {
  const teamId = await requireTeam(ctx);
  const modules = await listTeamModules(teamId);
  return {
    model: {
      modules: modules.map((m) => ({ slug: m.slug, title: m.title, status: m.status, files: Object.keys(m.file_index || {}) })),
      note: 'Team contribution drafts (any catalog kind). Not in the public catalog. W4H never runs run.sh.',
    },
    ui: { kind: 'team_modules', team_id: teamId, modules: modules.map((m) => ({ slug: m.slug, title: m.title, status: m.status, kind: m.kind })) },
    summary: modules.length ? `Team modules (${modules.length})` : 'No team modules yet',
  };
}

async function proposeSaveTeamModule(ctx, input) {
  const teamId = await requireTeam(ctx);
  if (!(await isTeamAdminOnTeam(ctx.user.id, teamId, ctx.user.role))) {
    throw new ToolError('Only a team Admin can save a module to the team.');
  }
  if (!ctx.conversationId) throw new ToolError('This chat has no conversation yet.');
  const title = String(input.title || '').trim().slice(0, 120);
  if (!title) throw new ToolError('Give the module a title.');
  const slug = String(input.slug || '').trim().toLowerCase();
  const summary = String(input.summary || '').trim().slice(0, 400);
  const conv = await query(
    `SELECT draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [ctx.conversationId, ctx.user.id]
  );
  const files = conv.rows[0]?.draft_files || {};
  let moduleKind = 'cli';
  try {
    moduleKind = inspectModuleFiles(files).kind;
  } catch {
    moduleKind = files['contribution.yaml'] || files['contribution.yml'] ? 'cli' : 'sql';
  }
  return {
    model: { proposed: true, note: 'Shown to the user to confirm. Saves this chat’s files to the team. Does not share them outside the team.' },
    ui: {
      kind: 'proposal',
      action: 'save_team_module',
      title: `Save “${title}” to your team`,
      module_title: title,
      slug: slug || undefined,
      summary,
      team_id: teamId,
      conversation_id: ctx.conversationId,
      module_kind: moduleKind,
    },
    summary: `Proposed saving “${title}” to the team`,
  };
}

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
  const { signals } = await listDatasetSignals(id, viewerOf(ctx));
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
        // ADR-035: what produced it, what it measures, whether it was checked.
        produced_by: s.provenance?.kind || 'import',
        method: s.provenance?.producer?.slug || null,
        measure: s.provenance?.measure || null,
        review_status: s.provenance?.review_status || 'source',
        only_this_project: s.provenance?.visibility === 'project',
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

/**
 * A row-count threshold alone lets a single subject's own records pass as a "cohort" summary
 * (e.g. 5+ readings for one subject_id): the disclosure risk is per-subject, not per-row. When
 * the result carries a known subject column, require K distinct subjects too, matching the
 * subject-count gate `kindCoverage` already uses in viz-queries.js.
 */
function numericSummary(columns, rows, subjectColName) {
  if (rows.length < K) return { summary: null, withheld: rows.length > 0 };
  if (subjectColName) {
    const subjects = new Set(rows.map((r) => r[subjectColName]).filter((v) => v != null)).size;
    if (subjects < K) return { summary: null, withheld: true };
  }
  const out = {};
  for (const c of columns) {
    const vals = rows.map((r) => Number(r[c.name])).filter((v) => Number.isFinite(v) && r0(c));
    if (vals.length < K) continue;
    const sum = vals.reduce((a, b) => a + b, 0);
    out[c.name] = { n: vals.length, mean: +(sum / vals.length).toFixed(4), min: Math.min(...vals), max: Math.max(...vals) };
  }
  const summary = Object.keys(out).length ? out : null;
  return { summary, withheld: !summary && rows.length > 0 };
}
const r0 = (c) => ['double precision', 'numeric', 'integer', 'bigint'].includes(c.type);

/**
 * Best-effort subject column for free SQL: match a result column name against this dataset's
 * registered subject columns (ADR-003/008 mapping). A query that filters to one subject in a
 * WHERE clause without selecting that column still slips past this, same as noted in
 * dev/pilot-security-questions.md §6 — this closes the common case, not every case.
 */
async function freeQuerySubjectColumn(ctx, datasetId, columns) {
  const known = new Set(columns.map((c) => c.name));
  try {
    const { signals } = await listDatasetSignals(datasetId, { projectId: ctx.projectId, user: ctx.user });
    for (const s of signals) if (s.subject && known.has(s.subject)) return s.subject;
  } catch {
    // Best-effort only: suppression still falls back to the row-count check below.
  }
  return null;
}

async function runQuery(ctx, { dataset_id, sql, purpose }) {
  const id = await requireDataset(ctx, dataset_id);
  return recordedQuery(ctx, id, sql, purpose, null, 'Ran a query');
}

/** Run scoped SQL, record and audit it, and split the result into model summary and screen table. */
async function recordedQuery(ctx, id, sql, purpose, extra, label) {
  let result;
  try {
    result = await runScopedQuery({ projectId: ctx.projectId, datasetId: id, sql });
  } catch (e) {
    if (e instanceof ScopedSqlError) throw new ToolError(e.message);
    throw e;
  }
  // ts_* tools already know their subject column (aliased literally "subject"); free SQL (run_query)
  // has to be matched against the dataset's registered mapping instead.
  const subjectColName = extra?.roles?.subject && result.columns.some((c) => c.name === extra.roles.subject)
    ? extra.roles.subject
    : await freeQuerySubjectColumn(ctx, id, result.columns);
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
  const { summary: numeric_summary, withheld } = numericSummary(result.columns, result.rows, subjectColName);
  return {
    // Values go to the screen only. The model sees the shape and cohort-level numbers.
    model: {
      query_id: saved.id,
      columns: result.columns,
      row_count: result.row_count,
      truncated: result.truncated,
      numeric_summary,
      note: withheld
        ? 'Withheld from you: this result is too small to summarize safely (fewer than 5 rows, or fewer than 5 distinct subjects). Tell the user you can’t describe it for privacy reasons and point them to the table on their screen — they can already see it there, run it themselves, or use Ask in SQL without AI.'
        : 'The user sees the rows in a table. You do not; describe the result from this summary.',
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
      ...(extra?.chart ? { chart: extra.chart } : {}),
      ...(extra?.roles ? { roles: extra.roles } : {}),
    },
    summary: `${label} (${result.row_count}${result.truncated ? '+' : ''} rows)`,
  };
}

// ---------------------------------------------------------------------------
// time series (ADR-034 §5a): typed operations compiled to scoped SQL
// ---------------------------------------------------------------------------

const viewerOf = (ctx) => ({ projectId: ctx.projectId, user: ctx.user });

async function boundSignal(id, name, ctx) {
  const b = await bindSignalFor(id, String(name || ''), viewerOf(ctx));
  if (!b) throw new ToolError(`Unknown signal "${name}"; use a name from list_dataset_signals`);
  return b;
}

function tsTool(builder, label) {
  return async (ctx, input) => {
    const id = await requireDataset(ctx, input.dataset_id);
    let built;
    try {
      built = await builder(id, input, ctx);
    } catch (e) {
      if (e instanceof TsError) throw new ToolError(e.message);
      throw e;
    }
    const out = await recordedQuery(ctx, id, built.sql, input.purpose || built.purpose,
      { chart: built.chart, roles: built.columns }, label);
    // Tell the model which columns to use if it saves the result as a signal.
    out.model.roles = built.columns;
    return out;
  };
}

const tsResample = tsTool(async (id, i, ctx) => buildResample(await boundSignal(id, i.signal, ctx), i), 'Resampled a signal');
const tsCoverage = tsTool(async (id, i, ctx) => buildCoverage(await boundSignal(id, i.signal, ctx), i), 'Measured coverage');
const tsRolling = tsTool(async (id, i, ctx) => buildRolling(await boundSignal(id, i.signal, ctx), i), 'Computed a rolling statistic');
const tsCompare = tsTool(async (id, i, ctx) => buildComparePeriods(await boundSignal(id, i.signal, ctx), i), 'Compared two periods');
const tsAlign = tsTool(async (id, i, ctx) => {
  const list = Array.isArray(i.signals) ? i.signals : [];
  const signals = [];
  for (const s of list.slice(0, 5)) signals.push({ bound: await boundSignal(id, s?.signal, ctx), value: s?.value, agg: s?.agg });
  return buildAlign(signals, i);
}, 'Aligned signals');

/** Chart through the in-app chart layer (ADR-029). The model gets shape and ranges, never subject keys. */
async function showChart(ctx, input) {
  const id = await requireDataset(ctx, input.dataset_id);
  const kind = String(input.kind || 'series');
  if (!['series', 'distribution', 'coverage', 'scatter'].includes(kind)) throw new ToolError('kind must be series, distribution, coverage or scatter');
  const body = {
    kind,
    signal: input.signal,
    value: input.value,
    agg: input.agg,
    bucket: input.bucket,
    start: input.start,
    end: input.end,
    group_by: input.per_subject === false ? 'none' : undefined,
    x: input.x,
    y: input.y,
  };
  const result = await runViz(id, body, viewerOf(ctx));
  if (!result.ok) throw new ToolError(result.error || 'Could not build that chart');
  const model = { kind, signal: result.signal || null, value: result.value || null, unit: result.unit || null };
  const all = [];
  // Row/point count alone isn't the right gate here: a chart grouped by subject with fewer than K
  // subjects is a small-group disclosure even when it has plenty of points (e.g. one subject's
  // hourly readings). `subjectCount` stays null for genuinely cohort-level results (ungrouped
  // series, or a signal with no subject mapping at all), where suppressing by K rows is enough.
  let subjectCount = null;
  if (kind === 'series') {
    const perSubject = (result.series || []).some((s) => s.key !== 'All subjects');
    if (perSubject) subjectCount = new Set((result.series || []).map((s) => s.key)).size;
    for (const s of result.series || []) for (const p of s.points || []) if (p[1] != null) all.push(p[1]);
    Object.assign(model, {
      series: perSubject ? suppress(subjectCount) : (result.series || []).length,
      bucket_seconds: result.bucket_seconds, start: result.start, end: result.end,
    });
  } else if (kind === 'distribution') {
    if (Array.isArray(result.box) && result.box.length) subjectCount = new Set(result.box.map((b) => b.key)).size;
    const tooFewSubjects = subjectCount != null && subjectCount < K;
    Object.assign(model, { n: tooFewSubjects ? '<5' : suppress(result.n), min: tooFewSubjects ? null : result.min, max: tooFewSubjects ? null : result.max });
  } else if (kind === 'coverage') {
    subjectCount = (result.subjects || []).length;
    Object.assign(model, { subjects: suppress(subjectCount), days: (result.days || []).length, resolution: result.resolution });
  } else {
    subjectCount = new Set((result.points || []).map((p) => p[2])).size;
    for (const p of result.points || []) all.push(p[1]);
    Object.assign(model, { points: suppress(subjectCount), x: result.x, y: result.y });
  }
  const tooFewSubjects = subjectCount != null && subjectCount < K;
  if (!tooFewSubjects && all.length >= K) {
    model.values = { n: all.length, min: Math.min(...all), max: Math.max(...all), mean: +(all.reduce((a, b) => a + b, 0) / all.length).toFixed(3) };
  }
  model.note = tooFewSubjects
    ? 'Figures withheld from you: this chart is grouped by fewer than 5 subjects, too small to describe safely. Tell the user you can’t summarize it for privacy reasons — it’s drawn on their screen and they can read it directly.'
    : 'The chart is on the user’s screen. Describe it from these ranges only.';
  return {
    model,
    ui: { kind: 'chart', viz_kind: kind, dataset_id: id, title: input.title || null, request: body, result },
    summary: `Drew a ${kind} chart`,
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

/**
 * Catalog first (ADR-035): reviewed methods for a measure, and signals already computed by one
 * in this project's datasets. Call before computing a known measure yourself.
 */
async function findMethod(ctx, { measure, query: text }) {
  const all = await listMeasures();
  const needle = String(measure || text || '').trim().toLowerCase();
  const matches = needle
    ? all.filter((m) => m.key === needle || m.key.includes(needle) || String(m.label).toLowerCase().includes(needle))
    : all;
  let datasets = [];
  if (ctx.projectId && (await canReadProject(ctx.projectId, ctx.user))) {
    datasets = (await query(`SELECT dataset_id FROM w4h.project_datasets WHERE project_id = $1::uuid`, [ctx.projectId])).rows.map((r) => r.dataset_id);
  }
  const out = [];
  for (const m of matches.slice(0, 8)) {
    const already = [];
    for (const d of datasets) {
      const r = await reviewedProducers(m.key, d);
      for (const s of r.signals) already.push({ dataset_id: d, signal: s.signal, method: s.slug, version: s.version });
    }
    const contribs = (await reviewedProducers(m.key)).contributions;
    out.push({
      measure: m.key,
      label: m.label,
      unit: m.unit,
      reviewed_methods: contribs.map((c) => ({ slug: c.slug, title: c.title, kind: c.kind, version: c.version, runs_in_app: !!c.runnable || c.kind === 'sql' })),
      already_computed: already,
    });
  }
  return {
    model: {
      measures: out,
      note: out.length
        ? 'Prefer an already computed signal, then a reviewed method (propose_run_analysis for SQL methods). Compute it yourself only if none fits, and say that yours is unreviewed.'
        : 'No registered measure matches. You may compute it; tag nothing.',
    },
    summary: `Looked up reviewed methods${needle ? ` for “${needle}”` : ''}`,
  };
}

async function proposeSaveAsSignal(ctx, { query_id, name, subject_column, time_column, value_columns, description, measure }) {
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
  let measureKey = null;
  try {
    measureKey = await resolveMeasure(measure);
  } catch (e) {
    if (e instanceof ProvenanceError) throw new ToolError(e.message);
    throw e;
  }
  const reviewed = measureKey ? await reviewedProducers(measureKey, q.dataset_id) : null;
  const hasReviewed = !!(reviewed && (reviewed.contributions.length || reviewed.signals.length));
  return {
    model: {
      proposed: true,
      note: 'Shown to the user to confirm; W4H re-runs the query and saves it as a derived signal, visible only to this project and unreviewed until a project member validates it.',
      ...(hasReviewed ? { reviewed_alternative: reviewed, warning: 'A reviewed method exists for this measure; tell the user.' } : {}),
    },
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
      measure: measureKey,
      reviewed_alternative: hasReviewed ? reviewed : null,
    },
    summary: `Proposed saving a derived signal ${signal}`,
  };
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

const ds = { dataset_id: { type: 'string', description: 'dataset_id from get_project_overview' } };
const tsSig = { signal: { type: 'string', description: 'signal name from list_dataset_signals' }, value: { type: 'string', description: 'numeric value column; default the first' } };
const tsInterval = { type: 'string', description: '1m, 5m, 10m, 15m, 30m, 1h, 6h, 12h, 1d, 1w, or minutes' };
const tsAgg = { type: 'string', enum: ['avg', 'min', 'max', 'sum', 'count', 'median'] };
const tsWindow = { start: { type: 'string', description: 'YYYY-MM-DD, optional' }, end: { type: 'string', description: 'YYYY-MM-DD, optional' } };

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
  { name: 'ts_resample', class: 'query', handler: tsResample,
    description: 'Time series: one value of a signal per subject per time bucket (e.g. hourly mean heart rate). Handles bucketing and time zones; prefer it to hand-written SQL.',
    input_schema: { type: 'object', properties: { ...ds, ...tsSig, interval: tsInterval, agg: tsAgg, ...tsWindow, purpose: { type: 'string' } }, required: ['dataset_id', 'signal'] } },
  { name: 'ts_align', class: 'query', handler: tsAlign,
    description: 'Time series: put 2–4 signals on one time grid per subject (e.g. heart rate and calories per minute) so they can be combined, like METs. Only buckets present in all signals unless keep_all.',
    input_schema: { type: 'object', properties: { ...ds,
      signals: { type: 'array', minItems: 2, maxItems: 4, items: { type: 'object', properties: { signal: { type: 'string' }, value: { type: 'string' }, agg: tsAgg }, required: ['signal'] } },
      interval: tsInterval, keep_all: { type: 'boolean' }, ...tsWindow, purpose: { type: 'string' } }, required: ['dataset_id', 'signals'] } },
  { name: 'ts_coverage', class: 'query', handler: tsCoverage,
    description: 'Time series: per subject, first/last day, days with data and valid days (days with at least min_hours hours that have samples, a wear-time proxy; default 10).',
    input_schema: { type: 'object', properties: { ...ds, signal: { type: 'string' }, min_hours: { type: 'integer', minimum: 1, maximum: 24 }, ...tsWindow }, required: ['dataset_id', 'signal'] } },
  { name: 'ts_rolling', class: 'query', handler: tsRolling,
    description: 'Time series: rolling statistic over the last `window` buckets per subject (e.g. 7-day rolling mean of daily resting heart rate). Gaps stay gaps.',
    input_schema: { type: 'object', properties: { ...ds, ...tsSig, interval: tsInterval, agg: tsAgg,
      window: { type: 'integer', minimum: 2, maximum: 366, description: 'Number of buckets, default 7' },
      stat: { type: 'string', enum: ['avg', 'min', 'max', 'sum'] }, ...tsWindow }, required: ['dataset_id', 'signal'] } },
  { name: 'ts_compare_periods', class: 'query', handler: tsCompare,
    description: 'Time series: per subject, a value in two periods and the difference: before/after a date, weekday vs weekend, or day (07–22h) vs night.',
    input_schema: { type: 'object', properties: { ...ds, ...tsSig, agg: tsAgg,
      split: { type: 'string', enum: ['date', 'weekday_weekend', 'day_night'] }, date: { type: 'string', description: 'YYYY-MM-DD when split is date' }, ...tsWindow }, required: ['dataset_id', 'signal', 'split'] } },
  { name: 'show_chart', class: 'aggregate', handler: showChart,
    description: 'Draw a chart for the user with the in-app chart layer: series (line over time), distribution (histogram), coverage (data per subject per day) or scatter (x/y signals). Downsampled; you get ranges only.',
    input_schema: { type: 'object', properties: { ...ds,
      kind: { type: 'string', enum: ['series', 'distribution', 'coverage', 'scatter'] },
      signal: { type: 'string' }, value: { type: 'string' }, agg: tsAgg,
      bucket: { type: 'string', description: '1m, 5m, 15m, 1h, 6h, 1d or auto' },
      per_subject: { type: 'boolean', description: 'series: one line per subject (default) or one for all' },
      x: { type: 'object', properties: { signal: { type: 'string' }, value: { type: 'string' } } },
      y: { type: 'object', properties: { signal: { type: 'string' }, value: { type: 'string' } } },
      title: { type: 'string' }, ...tsWindow }, required: ['dataset_id', 'kind'] } },
  { name: 'find_method', class: 'read', handler: findMethod,
    description: 'Catalog first: for a measure (e.g. mets, wear_compliance, hr_anomaly) list reviewed methods in the catalog and signals in this project already computed by one. Call before computing a known measure yourself.',
    input_schema: { type: 'object', properties: { measure: { type: 'string' }, query: { type: 'string', description: 'free text when you do not know the key' } } } },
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
      measure: { type: 'string', description: 'measure key from find_method when the result is a registered measure' },
    }, required: ['query_id', 'name', 'subject_column', 'value_columns'] } },
  { name: 'propose_save_report_draft', class: 'propose', handler: proposeSaveReportDraft,
    description: 'Propose saving a write-up (Markdown) as a project page. No identifiers. The user confirms.',
    input_schema: { type: 'object', properties: { title: { type: 'string' }, markdown: { type: 'string' } }, required: ['title', 'markdown'] } },
  { name: 'propose_navigation', class: 'propose', handler: proposeNavigation,
    description: 'Give the user a link to a W4H screen (for example /contributions or /docs/connect-redcap).',
    input_schema: { type: 'object', properties: { path: { type: 'string' }, label: { type: 'string' } }, required: ['path'] } },
  { name: 'list_module_draft', class: 'read', handler: wrapDraft(listModuleDraft),
    description: 'List prototype module files in this chat (in-memory draft). W4H never runs them.',
    input_schema: { type: 'object', properties: {} } },
  { name: 'read_module_file', class: 'read', handler: wrapDraft(readModuleFile),
    description: 'Read one prototype file in this chat by relative path.',
    input_schema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
  { name: 'write_module_file', class: 'read', handler: wrapDraft(writeModuleFile),
    description: 'Create or replace a prototype file in this chat (manifest.yaml, sql/*.sql, contribution.yaml, pal_events.yaml, README.md, …). Do not write secrets. W4H will not execute run.sh. File names: letters, numbers, dots, dashes, underscores and / only (no spaces). After drafting, propose_save_team_module saves them to the team.',
    input_schema: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] } },
  { name: 'start_contribution', class: 'read', handler: wrapDraft(startContribution),
    description: 'Start a team-private contribution draft of any catalog kind: notebook, cli, script, sql, postgres_extension, dataset. Writes skeleton files in this chat. Then fill them with write_module_file. For activPAL Events CSVs use start_activpal_importer instead. W4H never runs run.sh. Then propose_save_team_module.',
    input_schema: { type: 'object', properties: {
      kind: { type: 'string', enum: ['notebook', 'cli', 'script', 'sql', 'postgres_extension', 'dataset'] },
      title: { type: 'string' },
      slug: { type: 'string' },
      summary: {
        type: 'string',
        description: 'One plain-language sentence a non-technical lab member would read on a card. No implementation detail (line numbers, column indices, delimiters, parsing notes) — that belongs in the files, not here.',
      },
    }, required: ['kind', 'title'] } },
  { name: 'start_activpal_importer', class: 'read', handler: wrapDraft(startActivpalImporter),
    description: 'Start a custom activPAL Events CSV importer in this chat from the user’s header line only (column names, not data rows). PALAnalysis/PALbatch: Excel-serial Time, ActivityCode 0/1/2 plus custom codes, comma or semicolon. Writes contribution.yaml, pal_events.yaml, import_activpal.py. W4H never runs it. Then propose_save_team_module.',
    input_schema: { type: 'object', properties: {
      header_line: { type: 'string', description: 'One header line, e.g. Time,DataCount,Interval (s),ActivityCode,CumulativeStepCount' },
      delimiter: { type: 'string', description: 'comma, semicolon, or tab' },
      title: { type: 'string' },
      extra_activity_codes: { type: 'string', description: 'Optional note on custom ActivityCode values the team’s PAL software adds' },
    }, required: ['header_line'] } },
  { name: 'list_team_modules', class: 'read', handler: listTeamSqlModules,
    description: 'List this team’s private contribution drafts (any kind). Not the public catalog.',
    input_schema: { type: 'object', properties: {} } },
  { name: 'propose_save_team_module', class: 'propose', handler: proposeSaveTeamModule,
    description: 'Propose saving this chat’s files to the team. Any catalog kind. A team Admin confirms. Title: <Vendor> <device> · <what the files hold>, e.g. “PAL Technologies activPAL · CREA accelerometer”. Does not share it outside the team.',
    input_schema: { type: 'object', properties: {
      title: { type: 'string' },
      slug: { type: 'string' },
      summary: {
        type: 'string',
        description: 'One plain-language sentence a non-technical lab member would read on a card: what device/export this is for and what it loads. Never implementation detail — no line numbers, column indices, delimiters, or other parsing notes (those belong in the files themselves, e.g. a comment or README, not here).',
      },
    }, required: ['title'] } },
];

const BY_NAME = new Map(TOOLS.map((t) => [t.name, t]));

/** Tools offered for a context: project tools only inside a project. */
export function toolsFor(ctx) {
  const inProject = !!ctx.projectId;
  const always = [
    'list_contributions', 'search_help', 'find_method', 'propose_navigation',
    'list_module_draft', 'read_module_file', 'write_module_file', 'start_contribution', 'start_activpal_importer',
    'list_team_modules', 'propose_save_team_module',
  ];
  return TOOLS.filter((t) => inProject || always.includes(t.name));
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
