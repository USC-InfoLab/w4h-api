/**
 * Project analyses (ADR-032): the analyses a project has added to its Analytics tab,
 * built-ins first, with manifest-based readiness, producer run status and a Python
 * notebook export. Rows in w4h.project_analyses store only what differs from the
 * defaults: added catalog analyses, and hidden built-ins.
 */
import { query } from '../db.js';
import { listContributions } from './contributions.js';
import { listDatasetSignals, readContributionManifest } from './sql-contribution-engine.js';

export const BUILTIN_PREFIX = 'builtin:';

/** Built-in analyses: app components, added to every project by default. */
export const BUILTIN_ANALYSES = [
  {
    key: 'builtin:signal-explorer',
    title: 'Explore signals',
    summary: 'Chart any mapped signal as a time series, distribution, coverage map or scatter plot.',
    needs: 'any',
  },
  {
    key: 'builtin:cohort-summary',
    title: 'Wear and activity',
    summary: 'Wear (from heart rate) and METs for this dataset, stored so Analytics does not rescan every row.',
    needs: 'any',
    optIn: true,
  },
  {
    key: 'builtin:reports',
    title: 'Reports',
    summary: 'Notebook HTML snapshots on this project. They do not update when the data changes.',
    needs: 'none',
  },
  {
    key: 'builtin:cohort-compare',
    title: 'Cohort comparison',
    summary: 'Compare selected subjects against a control group (filter-based, not matched).',
    needs: 'cohort',
    optIn: true,
  },
  {
    // ADR-034 §5: opt-in, so projects that don't write SQL never see it.
    key: 'builtin:sql',
    title: 'Ask in SQL',
    summary: 'Write a read-only SELECT on this dataset; save a result as a derived signal.',
    needs: 'any',
    optIn: true,
  },
];

/** Built-ins every project Analytics tab starts with (not opt-in). */
export const DEFAULT_ANALYSIS_KEYS = BUILTIN_ANALYSES.filter((b) => !b.optIn).map((b) => b.key);

const BUILTIN_KEYS = new Set(BUILTIN_ANALYSES.map((b) => b.key));
const COHORT_SIGNAL_TYPES = ['heart_rate', 'calories', 'mets', 'mets_computed'];
const KEY_RE = /^[a-z0-9][a-z0-9:_.-]{0,119}$/i;

export function isBuiltinKey(key) {
  return BUILTIN_KEYS.has(String(key || ''));
}

export function isValidAnalysisKey(key) {
  return KEY_RE.test(String(key || ''));
}

function kindsOf(row) {
  const out = [];
  for (const k of [...(Array.isArray(row?.kinds) ? row.kinds : []), row?.kind]) {
    const v = String(k || '').trim();
    if (v && !out.includes(v)) out.push(v);
  }
  return out;
}

function isImporterSlug(slug) {
  return /-importer$|^w4h-load-/.test(String(slug || ''));
}

/**
 * Same rule as the app's isProjectAnalysisContribution (src/utils/contributionKinds.js):
 * SQL jobs, notebooks and CLIs; not importers, sample data or Postgres extensions.
 */
export function isAnalysisContribution(row) {
  const kinds = kindsOf(row);
  if (!kinds.length) return false;
  if (isImporterSlug(row.slug) || (row.runnable && !kinds.includes('sql'))) return false;
  if (kinds.includes('dataset') || kinds.includes('postgres_extension')) return false;
  return kinds.some((k) => k === 'sql' || k === 'notebook' || k === 'cli');
}

function signalTypesOf(signals) {
  return new Set((signals || []).map((s) => String(s.signal_type || '').toLowerCase()).filter(Boolean));
}

function builtinReadiness(builtin, types) {
  if (builtin.needs === 'none') return { state: 'ready', label: 'Ready' };
  if (!types) return { state: 'no_dataset', label: 'Pick a dataset' };
  if (!types.size) return { state: 'needs_data', label: 'Load data first' };
  if (builtin.needs === 'cohort' && !COHORT_SIGNAL_TYPES.some((t) => types.has(t))) {
    return { state: 'missing', label: 'Needs heart rate, calories or METs', missing: ['heart_rate'] };
  }
  return { state: 'ready', label: 'Ready' };
}

/** Analysis role and readiness for one catalog row against a dataset's signal types. */
export function contributionAnalysisInfo(row, types) {
  const kinds = kindsOf(row);
  const manifest = kinds.includes('sql') ? readContributionManifest(row.slug) : null;
  const produces = (manifest?.produces || [])
    .map((p) => String(p?.signal_type || '').trim())
    .filter(Boolean);
  const isProducer = Boolean(manifest && (produces.length || manifest.run?.materialize === true));
  const requires = (manifest?.requires || [])
    .map((r) => String(r?.signal_type || '').trim().toLowerCase())
    .filter(Boolean);
  const runsInApp = Boolean(row.runnable && kinds.includes('sql'));

  let readiness;
  if (!types) readiness = { state: 'no_dataset', label: 'Pick a dataset' };
  else if (!types.size) readiness = { state: 'needs_data', label: 'Load data first' };
  else if (kinds.includes('sql') && !manifest) {
    readiness = { state: 'unknown', label: 'Package not installed on this server' };
  } else if (requires.length) {
    const missing = requires.filter((t) => !types.has(t));
    readiness = missing.length
      ? { state: 'missing', label: `Needs ${missing.join(', ')}`, missing }
      : { state: 'ready', label: 'Ready' };
  } else if (!runsInApp) {
    readiness = { state: 'notebook', label: 'Run as notebook' };
  } else {
    readiness = { state: 'ready', label: 'Ready' };
  }

  return {
    role: isProducer ? 'producer' : 'view',
    produces,
    requires,
    runs_in_app: runsInApp,
    readiness,
  };
}

/** Last runs of a producer on a dataset, plus whether an import finished after the last success. */
async function producerStatus(datasetId, slug, produces, types) {
  const runs = await query(
    `SELECT r.id, r.status, r.started_at, r.finished_at, r.version,
            u.email AS started_by_email
     FROM w4h.contribution_runs r
     LEFT JOIN w4h.users u ON u.id = r.started_by
     WHERE r.dataset_id = $1 AND r.contribution_slug = $2
     ORDER BY r.started_at DESC
     LIMIT 10`,
    [datasetId, slug]
  );
  const last = runs.rows[0] || null;
  const lastSuccess = runs.rows.find((r) => r.status === 'succeeded') || null;
  let outOfDate = false;
  if (lastSuccess?.finished_at) {
    const imports = await query(
      `SELECT 1 FROM w4h.contribution_runs
       WHERE dataset_id = $1 AND status = 'succeeded'
         AND (contribution_slug ~ '-importer$' OR contribution_slug ~ '^w4h-load-')
         AND finished_at > $2
       LIMIT 1`,
      [datasetId, lastSuccess.finished_at]
    );
    outOfDate = imports.rowCount > 0;
  }
  const presentRun = (r) => r && {
    id: r.id,
    status: r.status,
    started_at: r.started_at,
    finished_at: r.finished_at,
    version: r.version || null,
    started_by: r.started_by_email || null,
  };
  return {
    output_present: produces.length > 0 && produces.every((t) => types?.has(t.toLowerCase())),
    last_run: presentRun(last),
    last_success: presentRun(lastSuccess),
    out_of_date: outOfDate,
  };
}

/** Is the dataset linked to the project? Readiness is only computed for linked datasets. */
export async function isDatasetLinked(projectId, datasetId) {
  const res = await query(
    `SELECT 1 FROM w4h.project_datasets WHERE project_id = $1::uuid AND dataset_id = $2`,
    [projectId, datasetId]
  );
  return res.rowCount > 0;
}

async function loadRows(projectId) {
  const res = await query(
    `SELECT pa.analysis_key, pa.hidden, pa.position, pa.settings, pa.added_at,
            u.email AS added_by_email
     FROM w4h.project_analyses pa
     LEFT JOIN w4h.users u ON u.id = pa.added_by
     WHERE pa.project_id = $1::uuid
     ORDER BY pa.position ASC, pa.added_at ASC`,
    [projectId]
  );
  return res.rows;
}

/**
 * The project's analyses for a dataset: `items` (what the tab shows) and `available`
 * (what + Add analysis can offer), each with readiness. datasetId may be null.
 */
export async function listProjectAnalyses(projectId, datasetId) {
  const rows = await loadRows(projectId);
  const byKey = new Map(rows.map((r) => [r.analysis_key, r]));

  let types = null;
  if (datasetId) {
    try {
      types = signalTypesOf((await listDatasetSignals(datasetId)).signals);
    } catch {
      types = new Set();
    }
  }

  const catalog = (await listContributions()).filter(isAnalysisContribution);
  const catalogBySlug = new Map(catalog.map((c) => [c.slug, c]));

  const items = [];
  for (const b of BUILTIN_ANALYSES) {
    const row = byKey.get(b.key);
    if (row?.hidden || (b.optIn && !row)) continue;
    items.push({
      key: b.key,
      type: 'builtin',
      role: 'view',
      title: b.title,
      summary: b.summary,
      readiness: builtinReadiness(b, types),
      position: row?.position ?? 0,
      settings: row?.settings || {},
      added_at: row?.added_at || null,
    });
  }

  for (const row of rows) {
    if (isBuiltinKey(row.analysis_key) || row.hidden) continue;
    const c = catalogBySlug.get(row.analysis_key);
    if (!c) {
      // Unpublished or removed from the catalog after it was added: keep it visible so an Admin can remove it.
      items.push({
        key: row.analysis_key,
        type: 'contribution',
        role: 'view',
        title: row.analysis_key,
        summary: 'No longer in the published catalog.',
        readiness: { state: 'unavailable', label: 'Not in the catalog' },
        position: row.position,
        settings: row.settings || {},
        added_at: row.added_at,
        added_by: row.added_by_email || null,
      });
      continue;
    }
    const info = contributionAnalysisInfo(c, types);
    const item = {
      key: c.slug,
      type: 'contribution',
      slug: c.slug,
      title: c.title || c.slug,
      summary: c.summary || '',
      kinds: kindsOf(c),
      language: c.language || null,
      version: c.version || null,
      repo_url: c.repo_url || null,
      position: row.position,
      settings: row.settings || {},
      added_at: row.added_at,
      added_by: row.added_by_email || null,
      ...info,
    };
    if (info.role === 'producer' && datasetId) {
      item.producer = await producerStatus(datasetId, c.slug, info.produces, types);
    }
    items.push(item);
  }

  items.sort((a, b) => (a.type === b.type ? 0 : a.type === 'builtin' ? -1 : 1) || a.position - b.position);

  const shown = new Set(items.map((i) => i.key));
  const available = [];
  for (const b of BUILTIN_ANALYSES) {
    if (shown.has(b.key)) continue;
    available.push({ key: b.key, type: 'builtin', role: 'view', title: b.title, summary: b.summary, readiness: builtinReadiness(b, types) });
  }
  for (const c of catalog) {
    if (shown.has(c.slug)) continue;
    available.push({
      key: c.slug,
      type: 'contribution',
      slug: c.slug,
      title: c.title || c.slug,
      summary: c.summary || '',
      kinds: kindsOf(c),
      version: c.version || null,
      ...contributionAnalysisInfo(c, types),
    });
  }
  const rank = { ready: 0, notebook: 1, unknown: 2, missing: 3, needs_data: 4, no_dataset: 5 };
  available.sort((a, b) => (rank[a.readiness.state] ?? 9) - (rank[b.readiness.state] ?? 9)
    || String(a.title).localeCompare(String(b.title)));

  return { dataset_id: datasetId || null, items, available };
}

/** Add (or un-hide) an analysis. Returns { ok, status, error }. */
export async function addProjectAnalysis(projectId, key, userId) {
  if (!isBuiltinKey(key)) {
    const c = (await listContributions()).find((row) => row.slug === key);
    if (!c) return { ok: false, status: 404, error: 'No published contribution with that slug' };
    if (!isAnalysisContribution(c)) {
      return { ok: false, status: 400, error: 'Only analyses can be added (not importers, sample data or extensions)' };
    }
  }
  const pos = await query(
    `SELECT COALESCE(MAX(position), 0) + 1 AS next FROM w4h.project_analyses WHERE project_id = $1::uuid`,
    [projectId]
  );
  await query(
    `INSERT INTO w4h.project_analyses (project_id, analysis_key, hidden, position, added_by)
     VALUES ($1::uuid, $2, false, $3, $4)
     ON CONFLICT (project_id, analysis_key)
     DO UPDATE SET hidden = false, updated_at = now()`,
    [projectId, key, pos.rows[0].next, userId || null]
  );
  return { ok: true };
}

/** Remove an analysis: a catalog analysis is deleted, a built-in is stored hidden. */
export async function removeProjectAnalysis(projectId, key, userId) {
  if (isBuiltinKey(key)) {
    await query(
      `INSERT INTO w4h.project_analyses (project_id, analysis_key, hidden, added_by)
       VALUES ($1::uuid, $2, true, $3)
       ON CONFLICT (project_id, analysis_key)
       DO UPDATE SET hidden = true, updated_at = now()`,
      [projectId, key, userId || null]
    );
    return { ok: true };
  }
  const res = await query(
    `DELETE FROM w4h.project_analyses WHERE project_id = $1::uuid AND analysis_key = $2`,
    [projectId, key]
  );
  return res.rowCount ? { ok: true } : { ok: false, status: 404, error: 'Analysis not added to this project' };
}

// ---------------------------------------------------------------------------
// Notebook export (ADR-032 §5): a Python client of the same API. The API key is read
// from the environment and never written into the file.
// ---------------------------------------------------------------------------

function md(text) {
  return { cell_type: 'markdown', metadata: {}, source: splitLines(text) };
}

function code(text) {
  return { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: splitLines(text) };
}

function splitLines(text) {
  const lines = String(text).replace(/\s+$/, '').split('\n');
  return lines.map((l, i) => (i < lines.length - 1 ? `${l}\n` : l));
}

function pyStr(value) {
  return JSON.stringify(String(value ?? ''));
}

const SETUP = `import os
import requests
import pandas as pd

API_BASE = os.environ.get("W4H_API_BASE", API_BASE_DEFAULT).rstrip("/")
API_KEY = os.environ.get("W4H_API_KEY")
if not API_KEY:
    raise SystemExit("Set W4H_API_KEY (Profile -> API keys in W4H) before running this notebook.")
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

def api(method, path, **kwargs):
    r = requests.request(method, f"{API_BASE}{path}", headers=HEADERS, timeout=120, **kwargs)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:500]}")
    return r.json()`;

function bodyCells(item, datasetId) {
  switch (item.key) {
    case 'builtin:signal-explorer':
      return [
        md('## Signals in this dataset\nThe same catalog the **Explore signals** card uses.'),
        code(`catalog = api("GET", f"/datasets/{DATASET_ID}/analytics/catalog")
signals = pd.DataFrame([{k: s.get(k) for k in ("name", "signal_type", "interval_minutes")} for s in catalog["signals"]])
signals`),
        md('## Chart one signal\nChange `SIGNAL` to any `name` above. The API returns downsampled points, not raw rows.'),
        code(`SIGNAL = signals["name"].iloc[0]
series = api("POST", f"/datasets/{DATASET_ID}/analytics/series", json={"kind": "series", "signal": SIGNAL})
frames = [pd.DataFrame(s["points"]).assign(subject=s["key"]) for s in series.get("series", []) if s.get("points")]
df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
print(series.get("value"), series.get("unit"), "bucket", series.get("bucket_seconds"), "s")
df.head(20)`),
      ];
    case 'builtin:cohort-compare':
      return [
        md('## Subjects and comparable signals'),
        code(`setup = api("GET", f"/datasets/{DATASET_ID}/analytics/cohort")
print(setup.get("note", ""))
pd.DataFrame(setup["signals"])`),
        md('## Selected vs control\nPick subject IDs; `control.mode` is `all`, `rest` or `ids`. Results are filter-based, not matched cohorts.'),
        code(`SELECTED = setup["subjects"][:3]
result = api("POST", f"/datasets/{DATASET_ID}/analytics/cohort", json={
    "subject_ids": SELECTED,
    "control": {"mode": "rest"},
})
pd.DataFrame([
    {"signal": name, "selected_avg": s["selected"].get("avg"), "control_avg": s["control"].get("avg"), "delta_avg": s.get("delta_avg")}
    for name, s in result["signals"].items()
])`),
      ];
    case 'builtin:sql':
      return [
        md('## Ask in SQL\nRuns as this project\'s read-only database role: only datasets linked to the project, 15 s and 1,000 rows. Table names are the `physical_table` values below.'),
        code(`signals = api("GET", f"/datasets/{DATASET_ID}/signals")
pd.DataFrame(signals.get("signals", []) if isinstance(signals, dict) else signals)`),
        code(`SQL = """
select 1 as example
"""
out = api("POST", f"/projects/{PROJECT_ID}/queries", json={"dataset_id": DATASET_ID, "sql": SQL})
pd.DataFrame(out["rows"])`),
      ];
    case 'builtin:reports':
      return [
        md('## Published reports\nHTML snapshots on this project. They do not update when data changes.'),
        code(`reports = api("GET", f"/projects/{PROJECT_ID}/reports")
pd.DataFrame(reports if isinstance(reports, list) else reports.get("reports") or [])`),
      ];
    case 'builtin:cohort-summary':
      return [
        md('## Wear and activity\nReads stored `wear_compliance` and `mets_summary` for this dataset. Project Admins can recompute first.'),
        code(`RECOMPUTE = False  # project Admins only
if RECOMPUTE:
    summary = api("POST", f"/datasets/{DATASET_ID}/summary/refresh")["summary"]
else:
    project = api("GET", f"/projects/{PROJECT_ID}")
    row = next((d for d in project.get("datasets", []) if str(d.get("id") or d.get("dataset_id")) == DATASET_ID), {})
    summary = row.get("summary") or {}
    if isinstance(summary, str):
        import json
        summary = json.loads(summary)
wear = summary.get("wear_compliance") or {}
print({k: wear.get(k) for k in ("subjects_total", "subjects_compliant", "compliance_pct", "median_daily_wear_pct", "computed_at")})
print(summary.get("mets_summary"))`),
      ];
    default:
      break;
  }

  if (item.runs_in_app || (item.kinds || []).includes('sql')) {
    const write = item.role === 'producer';
    return [
      md(`## Run ${item.title}\nThis calls the same vetted SQL job the app runs (ADR-023). ${
        write
          ? `It writes \`${(item.produces || []).join(', ') || 'a derived signal'}\` into the dataset, which needs ingest rights. Set \`WRITE_BACK = False\` for a preview.`
          : 'It returns a preview and writes nothing.'
      }`),
      code(`WRITE_BACK = ${write ? 'True' : 'False'}
result = api("POST", f"/datasets/{DATASET_ID}/contributions/{SLUG}/sql", json={"write_back": WRITE_BACK})
preview = result.get("preview") or result.get("rows") or []
print({k: v for k, v in result.items() if k not in ("preview", "rows")})
pd.DataFrame(preview).head(20)`),
    ];
  }

  return [
    md(`## Run ${item.title} locally\nThis contribution ships its own notebook/CLI. The cell clones the pinned version and points it at this dataset (\`${datasetId}\`); see the repo README for its commands.`),
    code(`import subprocess, pathlib
REPO = ${pyStr(item.repo_url || '')}
REF = ${pyStr(item.version ? `v${item.version}` : '')}
dest = pathlib.Path(SLUG)
if not dest.exists() and REPO:
    cmd = ["git", "clone", "--depth", "1"] + (["--branch", REF] if REF else []) + [REPO, str(dest)]
    subprocess.run(cmd, check=True)
os.environ["W4H_DATASET_ID"] = DATASET_ID
print("Cloned to", dest.resolve(), "- open its notebook, or run its CLI with W4H_DATASET_ID set.")`),
  ];
}

// ---------------------------------------------------------------------------
// R export: the same API calls as an R Markdown notebook (RStudio opens .Rmd as a
// notebook). httr2 + jsonlite; the key is read from the environment, never written.
// ---------------------------------------------------------------------------

function rStr(value) {
  return JSON.stringify(String(value ?? ''));
}

const R_SETUP = `library(httr2)
library(jsonlite)

API_BASE <- sub("/+$", "", Sys.getenv("W4H_API_BASE", API_BASE_DEFAULT))
API_KEY <- Sys.getenv("W4H_API_KEY")
if (!nzchar(API_KEY)) stop("Set W4H_API_KEY (Profile -> API keys in W4H) before running this notebook.")

# Calls the W4H API with your key. JSON comes back as data frames where it can
# (simplify = TRUE), or as plain nested lists (simplify = FALSE).
api <- function(method, path, body = NULL, simplify = TRUE) {
  req <- request(paste0(API_BASE, path)) |>
    req_method(method) |>
    req_auth_bearer_token(API_KEY) |>
    req_timeout(120) |>
    req_error(is_error = function(resp) FALSE)
  if (!is.null(body)) req <- req_body_json(req, body, auto_unbox = TRUE)
  resp <- req_perform(req)
  if (resp_status(resp) >= 400) {
    stop(sprintf("%s %s -> %d: %s", method, path, resp_status(resp), substr(resp_body_string(resp), 1, 500)))
  }
  fromJSON(resp_body_string(resp), simplifyVector = simplify, simplifyDataFrame = simplify)
}

# NULL -> NA, for fields that can be missing.
nz <- function(x) if (is.null(x)) NA else x`;

function rBodyCells(item, datasetId) {
  switch (item.key) {
    case 'builtin:signal-explorer':
      return [
        { md: '## Signals in this dataset\nThe same catalog the **Explore signals** card uses.' },
        { r: `catalog <- api("GET", paste0("/datasets/", DATASET_ID, "/analytics/catalog"))
signals <- catalog$signals[, intersect(c("name", "signal_type", "interval_minutes"), names(catalog$signals)), drop = FALSE]
signals` },
        { md: '## Chart one signal\nChange `SIGNAL` to any `name` above. The API returns downsampled points, not raw rows.' },
        { r: `SIGNAL <- signals$name[1]
series <- api("POST", paste0("/datasets/", DATASET_ID, "/analytics/series"), list(kind = "series", signal = SIGNAL))
s <- series$series
frames <- if (is.null(s) || !length(s)) list() else lapply(seq_len(nrow(s)), function(i) {
  p <- s$points[[i]]
  if (is.null(p) || !NROW(p)) NULL else cbind(as.data.frame(p), subject = s$key[i])
})
df <- do.call(rbind, frames)
cat(nz(series$value), nz(series$unit), "bucket", nz(series$bucket_seconds), "s\\n")
head(df, 20)` },
      ];
    case 'builtin:cohort-compare':
      return [
        { md: '## Subjects and comparable signals' },
        { r: `setup <- api("GET", paste0("/datasets/", DATASET_ID, "/analytics/cohort"))
cat(nz(setup$note), "\\n")
setup$signals` },
        { md: '## Selected vs control\nPick subject IDs; `control$mode` is `all`, `rest` or `ids`. Results are filter-based, not matched cohorts.' },
        { r: `SELECTED <- head(setup$subjects, 3)
result <- api("POST", paste0("/datasets/", DATASET_ID, "/analytics/cohort"), list(
  subject_ids = I(SELECTED),
  control = list(mode = "rest")
))
data.frame(
  signal = names(result$signals),
  selected_avg = sapply(result$signals, function(s) nz(s$selected$avg)),
  control_avg = sapply(result$signals, function(s) nz(s$control$avg)),
  delta_avg = sapply(result$signals, function(s) nz(s$delta_avg))
)` },
      ];
    case 'builtin:sql':
      return [
        { md: "## Ask in SQL\nRuns as this project's read-only database role: only datasets linked to the project, 15 s and 1,000 rows. Table names are the `physical_table` values below." },
        { r: `signals <- api("GET", paste0("/datasets/", DATASET_ID, "/signals"))
if (is.list(signals) && !is.null(signals$signals)) signals$signals else signals` },
        { r: `SQL <- "
select 1 as example
"
out <- api("POST", paste0("/projects/", PROJECT_ID, "/queries"), list(dataset_id = DATASET_ID, sql = SQL))
out$rows` },
      ];
    case 'builtin:reports':
      return [
        { md: '## Published reports\nHTML snapshots on this project. They do not update when data changes.' },
        { r: `reports <- api("GET", paste0("/projects/", PROJECT_ID, "/reports"))
if (is.list(reports) && !is.null(reports$reports)) reports$reports else reports` },
      ];
    case 'builtin:cohort-summary':
      return [
        { md: '## Wear and activity\nReads stored `wear_compliance` and `mets_summary` for this dataset. Project Admins can recompute first.' },
        { r: `RECOMPUTE <- FALSE  # project Admins only
if (RECOMPUTE) {
  summary <- api("POST", paste0("/datasets/", DATASET_ID, "/summary/refresh"))$summary
} else {
  project <- api("GET", paste0("/projects/", PROJECT_ID), simplify = FALSE)
  row <- Filter(function(d) identical(as.character(if (!is.null(d$dataset_id)) d$dataset_id else d$id), DATASET_ID), project$datasets)
  summary <- if (length(row)) row[[1]]$summary else list()
  if (is.character(summary)) summary <- fromJSON(summary, simplifyVector = FALSE)
}
wear <- if (is.null(summary$wear_compliance)) list() else summary$wear_compliance
str(wear[intersect(c("subjects_total", "subjects_compliant", "compliance_pct", "median_daily_wear_pct", "computed_at"), names(wear))])
str(summary$mets_summary)` },
      ];
    default:
      break;
  }

  if (item.runs_in_app || (item.kinds || []).includes('sql')) {
    const write = item.role === 'producer';
    return [
      { md: `## Run ${item.title}\nThis calls the same vetted SQL job the app runs (ADR-023). ${
        write
          ? `It writes \`${(item.produces || []).join(', ') || 'a derived signal'}\` into the dataset, which needs ingest rights. Set \`WRITE_BACK <- FALSE\` for a preview.`
          : 'It returns a preview and writes nothing.'
      }` },
      { r: `WRITE_BACK <- ${write ? 'TRUE' : 'FALSE'}
result <- api("POST", paste0("/datasets/", DATASET_ID, "/contributions/", SLUG, "/sql"), list(write_back = WRITE_BACK))
preview <- if (!is.null(result$preview)) result$preview else result$rows
str(result[setdiff(names(result), c("preview", "rows"))])
head(as.data.frame(preview), 20)` },
    ];
  }

  return [
    { md: `## Run ${item.title} locally\nThis contribution ships its own notebook/CLI (Python). The chunk clones the pinned version and points it at this dataset (\`${datasetId}\`); see the repo README for its commands.` },
    { r: `REPO <- ${rStr(item.repo_url || '')}
REF <- ${rStr(item.version ? `v${item.version}` : '')}
if (!dir.exists(SLUG) && nzchar(REPO)) {
  args <- c("clone", "--depth", "1", if (nzchar(REF)) c("--branch", REF), REPO, SLUG)
  system2("git", args)
}
Sys.setenv(W4H_DATASET_ID = DATASET_ID)
cat("Cloned to", normalizePath(SLUG, mustWork = FALSE), "- open its notebook, or run its CLI with W4H_DATASET_ID set.\\n")` },
  ];
}

/** Build an R Markdown notebook (.Rmd) for one project analysis against one dataset. */
export function buildAnalysisRmd({ item, projectId, datasetId, apiBase, generatedAt = new Date() }) {
  const provenance = {
    project_id: String(projectId),
    dataset_id: String(datasetId),
    analysis: item.key,
    contribution_version: item.version || null,
    generated_at: generatedAt.toISOString(),
  };
  const title = String(item.title || item.key).replace(/"/g, "'");
  const parts = [
    `---\ntitle: "${title}"\noutput: html_notebook\n---`,
    `${item.summary || ''}\n\nGenerated by W4H (ADR-032). It calls the W4H API with **your own** API key, so you see only what your project membership allows.\n\n1. \`install.packages(c("httr2", "jsonlite"))\`\n2. Set \`W4H_API_KEY\` (Profile → API keys), for example in \`~/.Renviron\`, and if needed \`W4H_API_BASE\`.\n3. Run the chunks.`,
    '```{r provenance}\n# Provenance\nPROVENANCE <- ' +
      `list(${Object.entries(provenance).map(([k, v]) => `${k} = ${v == null ? 'NA' : rStr(v)}`).join(', ')})` +
      '\n```',
    '```{r setup}\n' +
      `API_BASE_DEFAULT <- ${rStr(apiBase || 'http://localhost:2026')}\nPROJECT_ID <- ${rStr(projectId)}\nDATASET_ID <- ${rStr(datasetId)}\nSLUG <- ${rStr(item.slug || '')}\n${R_SETUP}` +
      '\n```',
    ...rBodyCells(item, datasetId).map((c) => (c.md != null ? c.md : '```{r}\n' + c.r + '\n```')),
  ];
  return `${parts.join('\n\n')}\n`;
}

/** Build a Python .ipynb (nbformat 4) for one project analysis against one dataset. */
export function buildAnalysisNotebook({ item, projectId, datasetId, apiBase, generatedAt = new Date() }) {
  const provenance = {
    project_id: String(projectId),
    dataset_id: String(datasetId),
    analysis: item.key,
    contribution_version: item.version || null,
    generated_at: generatedAt.toISOString(),
  };
  const cells = [
    md(`# ${item.title}\n\n${item.summary || ''}\n\nGenerated by W4H (ADR-032). It calls the W4H API with **your own** API key, so you see only what your project membership allows.\n\n1. \`pip install requests pandas\`\n2. Set \`W4H_API_KEY\` (Profile → API keys) and, if needed, \`W4H_API_BASE\`.\n3. Run the cells.`),
    code(`# Provenance\nPROVENANCE = ${JSON.stringify(provenance, null, 4).replace(/null/g, 'None')}`),
    code(`API_BASE_DEFAULT = ${pyStr(apiBase || 'http://localhost:2026')}
PROJECT_ID = ${pyStr(projectId)}
DATASET_ID = ${pyStr(datasetId)}
SLUG = ${pyStr(item.slug || '')}
${SETUP}`),
    ...bodyCells(item, datasetId),
  ];
  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: { name: 'python3', display_name: 'Python 3', language: 'python' },
      language_info: { name: 'python' },
      w4h: provenance,
    },
    cells,
  };
}
