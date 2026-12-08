/**
 * IRB access report for one project (MVP H-09 / H-09b, ADR-011).
 *
 * A filtered summary of w4h.audit_log for IRB review: who had access to the study, who
 * accessed or changed its data, and how access changed during the period. It is not a
 * dump of the raw ledger: no IP addresses, user agents or event payloads, and nothing
 * from unrelated projects or teams.
 *
 * Scope: events on the project, and events on any dataset linked to it (now, or linked
 * or unlinked at any time). Dataset events are counted whichever project they ran from,
 * so the report shows every audited access to the study's data.
 */
import { query } from '../db.js';
import { isSuperAdmin } from './utils/user.js';

export const MAX_SCOPED_EVENTS = 200000;
export const MAX_LISTED_EVENTS = 1000;
const MAX_PERIOD_DAYS = 366 * 6; // HIPAA retention is 6 years (H-03).

const DATA_ACCESS = new Set([
  'dataset.query',
  'project.query',
  'project.report.view',
  'project.analysis.notebook_export',
]);

const DATA_CHANGE_PREFIXES = ['dataset.import', 'dataset.derive', 'dataset.signal.validate', 'dataset.signal.measure'];
const DATA_CHANGE = new Set(['dataset.delete', 'dataset.summary.refresh']);

const ACCESS_CHANGE_PREFIXES = ['project.member.', 'project.team.', 'sharing.'];
const ACCESS_CHANGE = new Set([
  'project.dataset.link',
  'project.dataset.unlink',
  'project.datasets.update',
  'dataset.signal.share',
  'dataset.signal.unshare',
]);

const ACTION_LABELS = {
  'dataset.query': 'Queried dataset',
  'project.query': 'Ran a project SQL query',
  'project.report.view': 'Opened a project report',
  'project.analysis.notebook_export': 'Exported an analysis notebook',
  'dataset.import.csv': 'Imported data',
  'dataset.import.full_reimport': 'Re-imported all data',
  'dataset.import.update': 'Imported new data',
  'dataset.derive': 'Saved derived data',
  'dataset.derived.save': 'Saved a derived signal',
  'dataset.signal.validate': 'Validated a signal',
  'dataset.signal.measure': 'Set a signal measure',
  'dataset.delete': 'Deleted dataset',
  'dataset.summary.refresh': 'Refreshed dataset summary',
  'project.member.add': 'Added a member',
  'project.member.role': 'Changed a member’s role',
  'project.member.remove': 'Removed a member',
  'project.team.invite': 'Invited a team',
  'project.team.accept': 'Team accepted invitation',
  'project.team.remove': 'Removed a team',
  'project.dataset.link': 'Linked a dataset',
  'project.dataset.unlink': 'Unlinked a dataset',
  'project.datasets.update': 'Updated linked datasets',
  'sharing.create': 'Shared a dataset',
  'sharing.revoke': 'Revoked a dataset share',
  'dataset.signal.share': 'Shared a signal',
  'dataset.signal.unshare': 'Stopped sharing a signal',
};

const MEMBER_ROLE_LABELS = { owner: 'Admin', editor: 'User', viewer: 'User', admin: 'Admin' };

/** data_access | data_change | access_change | denied | other — or null for excluded rows. */
export function categorizeAction(action) {
  const a = String(action || '');
  if (!a || a.startsWith('audit.') || a.startsWith('project.irb_report')) return null;
  if (/(_denied|_failed|\.denied|\.failed)$/.test(a)) return 'denied';
  if (DATA_ACCESS.has(a)) return 'data_access';
  if (DATA_CHANGE.has(a) || DATA_CHANGE_PREFIXES.some((p) => a.startsWith(p))) return 'data_change';
  if (ACCESS_CHANGE.has(a) || ACCESS_CHANGE_PREFIXES.some((p) => a.startsWith(p))) return 'access_change';
  return 'other';
}

export function actionLabel(action) {
  return ACTION_LABELS[action] || String(action || '');
}

/** { from, to } as Date; defaults to the last 365 days. Throws on a bad or oversized range. */
export function parsePeriod({ from, to, days } = {}) {
  const now = new Date();
  const parseDay = (s, endOfDay) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(String(s))) throw new RangeError('Dates must be YYYY-MM-DD');
    const d = new Date(`${s}T00:00:00.000Z`);
    if (Number.isNaN(d.getTime())) throw new RangeError('Invalid date');
    if (endOfDay) d.setUTCDate(d.getUTCDate() + 1);
    return d;
  };
  let end = to ? parseDay(to, true) : now;
  let start;
  if (from) start = parseDay(from, false);
  else {
    const n = Math.min(MAX_PERIOD_DAYS, Math.max(1, Number.parseInt(String(days || '365'), 10) || 365));
    start = new Date(end.getTime() - n * 86400000);
  }
  if (start >= end) throw new RangeError('The start date must be before the end date');
  if (end.getTime() - start.getTime() > MAX_PERIOD_DAYS * 86400000) {
    throw new RangeError('The period can be at most 6 years');
  }
  return { from: start, to: end };
}

function relationLabel({ memberRole, isTeamAdmin, platformRole }) {
  if (memberRole) return MEMBER_ROLE_LABELS[memberRole] || 'User';
  if (isTeamAdmin) return 'Team admin (not a project member)';
  if (isSuperAdmin(platformRole)) return 'Super admin';
  return 'Not on this project';
}

function viaOf(row) {
  const v = row.details?.auth_via;
  return v === 'api_key' ? 'api_key' : v === 'jwt' ? 'app' : 'unknown';
}

/**
 * Turn scoped audit rows into the report body. Pure: rows in, report out.
 * rows: { timestamp, user_id, action, resource_type, resource_id, details }
 */
export function summarizeEvents(rows, { people = [], datasets = [] } = {}) {
  const datasetName = new Map(datasets.map((d) => [String(d.id), d.name || String(d.id)]));
  const byUser = new Map();
  const ensure = (uid) => {
    const key = uid == null ? 'system' : String(uid);
    if (!byUser.has(key)) {
      byUser.set(key, {
        user_id: uid ?? null,
        data_access_count: 0,
        data_change_count: 0,
        first_access: null,
        last_access: null,
        datasets: new Set(),
        via: { app: 0, api_key: 0, unknown: 0 },
      });
    }
    return byUser.get(key);
  };
  for (const p of people) ensure(p.user_id);

  const totals = { data_access: 0, data_change: 0, access_change: 0, denied: 0, other: 0 };
  const listed = { access_change: [], denied: [], data_change: [] };
  const other = new Map();
  const events = [];

  for (const row of rows) {
    const category = categorizeAction(row.action);
    if (!category) continue;
    totals[category] += 1;
    const ds =
      row.resource_type === 'dataset'
        ? String(row.resource_id || '')
        : String(row.details?.dataset_id || '');
    const event = {
      timestamp: new Date(row.timestamp).toISOString(),
      user_id: row.user_id ?? null,
      category,
      action: row.action,
      description: actionLabel(row.action),
      dataset_id: ds || null,
      dataset_name: ds ? datasetName.get(ds) || ds : null,
      subject_user_id:
        row.resource_type === 'project_member' ? Number(row.resource_id) || null : null,
      via: viaOf(row),
    };
    events.push(event);

    if (category === 'data_access' || category === 'data_change') {
      const u = ensure(row.user_id);
      if (category === 'data_access') u.data_access_count += 1;
      else u.data_change_count += 1;
      if (!u.first_access || event.timestamp < u.first_access) u.first_access = event.timestamp;
      if (!u.last_access || event.timestamp > u.last_access) u.last_access = event.timestamp;
      if (event.dataset_name) u.datasets.add(event.dataset_name);
      u.via[event.via] += 1;
    }
    if (category === 'other') other.set(row.action, (other.get(row.action) || 0) + 1);
    else if (listed[category]) listed[category].push(event);
  }

  const byUserOut = [...byUser.values()].map((u) => ({ ...u, datasets: [...u.datasets].sort() }));
  return {
    totals,
    by_user: byUserOut,
    access_changes: listed.access_change.slice(-MAX_LISTED_EVENTS),
    data_changes: listed.data_change.slice(-MAX_LISTED_EVENTS),
    denied: listed.denied.slice(-MAX_LISTED_EVENTS),
    other_activity: [...other.entries()]
      .map(([action, count]) => ({ action, count }))
      .sort((a, b) => b.count - a.count),
    events,
  };
}

const csvCell = (v) => {
  const s = v == null ? '' : String(v);
  // Neutralize spreadsheet formulas, then quote.
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
};

/** Event-level CSV for the report (one row per audited event in scope). */
export function reportToCsv(report) {
  const users = new Map(report.people.map((p) => [String(p.user_id), p]));
  const header = [
    'timestamp_utc', 'user_name', 'user_email', 'relation', 'category', 'action',
    'description', 'dataset', 'affected_user', 'via',
  ];
  const lines = [
    `# IRB access report: ${report.project.name}`,
    `# IRB protocol: ${report.project.irb_protocol_id || 'not set'}`,
    `# Period (UTC): ${report.period.from} to ${report.period.to}`,
    `# Generated ${report.generated_at} by ${report.generated_by?.email || ''}`,
    header.join(','),
  ].map((l) => (l.startsWith('#') ? csvCell(l) : l));
  for (const e of report.events) {
    const u = users.get(String(e.user_id)) || {};
    const affected = e.subject_user_id != null ? users.get(String(e.subject_user_id)) : null;
    lines.push(
      [
        e.timestamp, u.name || (e.user_id == null ? 'system' : `#${e.user_id}`), u.email || '',
        u.relation || '', e.category, e.action, e.description, e.dataset_name || '',
        affected ? affected.email || affected.name : '', e.via,
      ].map(csvCell).join(',')
    );
  }
  return `${lines.join('\n')}\n`;
}

/** Build the full report from the database. `generatedBy` is req.user. */
export async function buildIrbAccessReport(projectId, period, generatedBy) {
  const pid = String(projectId);
  const projRes = await query(
    `SELECT p.id::text AS id, p.slug, p.name, p.status, p.irb_protocol_id,
            p.irb_expiry_date::text AS irb_expiry_date, p.team_id::text AS team_id, t.name AS team_name
     FROM w4h.projects p LEFT JOIN w4h.teams t ON t.id = p.team_id
     WHERE p.id = $1::uuid`,
    [pid]
  );
  const project = projRes.rows[0];
  if (!project) return null;

  // Every dataset this project has ever used, so its events stay in the report after it is
  // unlinked or deleted: linked now; linked or unlinked one at a time; any set saved with
  // PUT /projects/:id/datasets (the app's path, logged with the full dataset_ids list); and
  // datasets deleted while linked here. A deleted dataset keeps the name its delete event recorded.
  const dsRes = await query(
    `WITH ids AS (
       SELECT dataset_id::text AS id FROM w4h.project_datasets WHERE project_id = $1::uuid
       UNION
       SELECT COALESCE(a.details->>'dataset_id', a.resource_id)
       FROM w4h.audit_log a
       WHERE a.action IN ('project.dataset.link', 'project.dataset.unlink')
         AND a.details->>'project_id' IN ($1::text, $2::text)
       UNION
       SELECT jsonb_array_elements_text(a.details->'dataset_ids')
       FROM w4h.audit_log a
       WHERE a.action = 'project.datasets.update'
         AND a.details->>'project_id' IN ($1::text, $2::text)
         AND jsonb_typeof(a.details->'dataset_ids') = 'array'
       UNION
       SELECT a.resource_id
       FROM w4h.audit_log a
       WHERE a.action = 'dataset.delete'
         AND jsonb_typeof(a.details->'project_ids') = 'array'
         AND (a.details->'project_ids') ?| ARRAY[$1::text, $2::text]
     )
     SELECT ids.id,
            COALESCE(d.name, (
              SELECT a.details->>'name'
              FROM w4h.audit_log a
              WHERE a.action = 'dataset.delete' AND a.resource_type = 'dataset' AND a.resource_id = ids.id
              ORDER BY a.timestamp DESC
              LIMIT 1
            )) AS name,
            (d.id IS NULL) AS deleted,
            pd.approved_at AS linked_at, (pd.dataset_id IS NOT NULL) AS linked_now
     FROM ids
     LEFT JOIN w4h.datasets d ON d.id = ids.id
     LEFT JOIN w4h.project_datasets pd ON pd.project_id = $1::uuid AND pd.dataset_id = ids.id
     WHERE ids.id IS NOT NULL
     ORDER BY linked_now DESC, name NULLS LAST`,
    [pid, project.slug || pid]
  );
  const datasets = dsRes.rows.map((r) => ({
    id: r.id,
    name: r.name || r.id,
    deleted: !!r.deleted,
    linked_now: !!r.linked_now,
    linked_at: r.linked_at ? new Date(r.linked_at).toISOString() : null,
  }));
  const datasetIds = datasets.map((d) => d.id);

  const evRes = await query(
    `SELECT a.timestamp, a.user_id, a.action, a.resource_type, a.resource_id, a.details
     FROM w4h.audit_log a
     WHERE a.timestamp >= $1::timestamptz AND a.timestamp < $2::timestamptz
       AND a.action NOT LIKE 'audit.%' AND a.action NOT LIKE 'project.irb_report%'
       AND (
         (a.resource_type = 'project' AND a.resource_id IN ($3::text, $4::text))
         OR a.details->>'project_id' IN ($3::text, $4::text)
         OR a.details->>'target_project_id' = $3::text
         OR (a.resource_type = 'dataset' AND a.resource_id = ANY($5::text[]))
         OR (a.resource_type = 'dataset_share' AND a.details->>'dataset_id' = ANY($5::text[]))
       )
     ORDER BY a.timestamp
     LIMIT ${MAX_SCOPED_EVENTS + 1}`,
    [period.from.toISOString(), period.to.toISOString(), pid, project.slug, datasetIds]
  );
  const truncated = evRes.rows.length > MAX_SCOPED_EVENTS;
  const rows = truncated ? evRes.rows.slice(0, MAX_SCOPED_EVENTS) : evRes.rows;

  // People: current members, the owning team's admins, and anyone who appears in an event.
  const eventUserIds = new Set();
  for (const r of rows) {
    if (r.user_id != null) eventUserIds.add(Number(r.user_id));
    if (r.resource_type === 'project_member' && Number(r.resource_id)) eventUserIds.add(Number(r.resource_id));
  }
  const peopleRes = await query(
    `SELECT u.id AS user_id, u.name, u.email, u.role AS platform_role, u.status,
            pm.role AS member_role, pm.joined_at,
            (tm.role = 'team_admin') AS is_team_admin
     FROM w4h.users u
     LEFT JOIN w4h.project_members pm ON pm.project_id = $1::uuid AND pm.user_id = u.id
     LEFT JOIN w4h.team_members tm ON tm.team_id = $2::uuid AND tm.user_id = u.id
     WHERE pm.user_id IS NOT NULL
        OR (tm.role = 'team_admin')
        OR u.id = ANY($3::int[])`,
    [pid, project.team_id, [...eventUserIds]]
  );
  const people = peopleRes.rows.map((r) => ({
    user_id: r.user_id,
    name: r.name,
    email: r.email,
    relation: relationLabel({
      memberRole: r.member_role,
      isTeamAdmin: !!r.is_team_admin,
      platformRole: r.platform_role,
    }),
    current_member: !!r.member_role,
    account_status: r.status || 'active',
    joined_at: r.joined_at ? new Date(r.joined_at).toISOString() : null,
  }));

  const summary = summarizeEvents(rows, { people, datasets });
  const activity = new Map(summary.by_user.map((u) => [String(u.user_id), u]));
  const peopleOut = people
    .map((p) => {
      const a = activity.get(String(p.user_id)) || {};
      return {
        ...p,
        data_access_count: a.data_access_count || 0,
        data_change_count: a.data_change_count || 0,
        first_access: a.first_access || null,
        last_access: a.last_access || null,
        datasets: a.datasets || [],
        via: a.via || { app: 0, api_key: 0, unknown: 0 },
      };
    })
    .sort(
      (a, b) =>
        Number(b.current_member) - Number(a.current_member) ||
        b.data_access_count - a.data_access_count ||
        String(a.name).localeCompare(String(b.name))
    );

  return {
    project: {
      id: project.id,
      slug: project.slug,
      name: project.name,
      status: project.status,
      team_name: project.team_name || null,
      irb_protocol_id: project.irb_protocol_id || null,
      irb_expiry_date: project.irb_expiry_date || null,
    },
    period: { from: period.from.toISOString(), to: period.to.toISOString() },
    generated_at: new Date().toISOString(),
    generated_by: generatedBy ? { name: generatedBy.name || null, email: generatedBy.email || null } : null,
    coverage:
      'Counts audited events only: dataset queries and analytics, project SQL queries, report views, ' +
      'notebook exports, imports and derived data, membership, dataset links and shares. ' +
      'Opening dataset pages and summaries is not audited. "Via" (app or API key) is recorded from ' +
      'December 2026; earlier events show "not recorded" (CSV: "unknown").',
    truncated,
    datasets,
    people: peopleOut,
    totals: summary.totals,
    access_changes: summary.access_changes,
    data_changes: summary.data_changes,
    denied: summary.denied,
    other_activity: summary.other_activity,
    events: summary.events,
  };
}
