/**
 * Team-private contribution drafts (ADR-037): any catalog kind.
 * Files in Postgres. W4H never executes run.sh. Notebooks are files in the zip, not hosted.
 */
import yaml from 'js-yaml';
import { query } from '../db.js';
import { draftFileIndex, publicFiles, zipDraftFiles, safeDraftPath } from './ai/module-draft.js';

const MAX_FILES = 40;
const MAX_FILE_BYTES = 80_000;
const MAX_TOTAL_BYTES = 400_000;
const SLUG_RE = /^[a-z][a-z0-9-]{1,62}$/;
const STATUSES = new Set(['draft', 'ready', 'submitted']);
/** Same kinds as w4h.contributions, plus ingest as an importer alias. */
export const MODULE_KINDS = new Set([
  'notebook', 'cli', 'script', 'postgres_extension', 'dataset', 'sql', 'ingest', 'import_spec',
]);

export function normalizeModuleKind(raw) {
  const k = String(raw || '').trim().toLowerCase();
  if (k === 'ingest') return 'ingest';
  if (MODULE_KINDS.has(k)) return k;
  throw Object.assign(
    new Error('Kind must be notebook, cli, script, sql, postgres_extension, dataset, ingest (file importer) or import_spec.'),
    { status: 400 }
  );
}

export function languageForKind(kind) {
  if (kind === 'sql' || kind === 'postgres_extension') return 'sql';
  if (kind === 'dataset') return 'csv';
  if (kind === 'import_spec') return 'yaml';
  return 'python';
}

function slugify(raw) {
  const s = String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 63);
  if (SLUG_RE.test(s)) return s;
  const padded = `m-${s}`.replace(/[^a-z0-9-]/g, '').slice(0, 63);
  if (SLUG_RE.test(padded)) return padded;
  throw Object.assign(new Error('Use a short slug (letters, numbers, dashes).'), { status: 400 });
}

function assertFiles(files) {
  const names = Object.keys(files || {});
  if (names.length > MAX_FILES) throw Object.assign(new Error(`A module can have at most ${MAX_FILES} files.`), { status: 400 });
  let total = 0;
  for (const path of names) {
    safeDraftPath(path);
    const n = Buffer.byteLength(String(files[path] || ''), 'utf8');
    if (n > MAX_FILE_BYTES) throw Object.assign(new Error(`Keep ${path} under ${MAX_FILE_BYTES} bytes.`), { status: 400 });
    total += n;
  }
  if (total > MAX_TOTAL_BYTES) throw Object.assign(new Error('Module is too large.'), { status: 400 });
  return files || {};
}

function loadYaml(raw, name) {
  let doc;
  try {
    doc = yaml.load(String(raw));
  } catch (e) {
    throw Object.assign(new Error(`${name} is not valid YAML: ${e.message}`), { status: 400 });
  }
  if (!doc || typeof doc !== 'object') {
    throw Object.assign(new Error(`${name} must be a mapping.`), { status: 400 });
  }
  return doc;
}

/** Detect catalog kind from contribution.yaml or ADR-023/016 manifest.yaml. Never executed. */
export function inspectModuleFiles(files) {
  const src = files && typeof files === 'object' ? files : {};
  // ADR-041: an import spec (spec.yaml + fixtures/ + expected/). Data, never executed; the
  // browser applies it. Only the shape is checked here; the app validates the rules.
  const specRaw = src['spec.yaml'] || src['spec.yml'];
  if (specRaw) {
    const spec = loadYaml(specRaw, 'spec.yaml');
    if (Number(spec.spec) !== 1) {
      throw Object.assign(new Error('spec.yaml must start with "spec: 1".'), { status: 400 });
    }
    if (!Array.isArray(spec.kinds) || !spec.kinds.length) {
      throw Object.assign(new Error('spec.yaml needs at least one entry under kinds.'), { status: 400 });
    }
    return { kind: 'import_spec', spec };
  }
  const contribRaw = src['contribution.yaml'] || src['contribution.yml'];
  const manifestRaw = src['manifest.yaml'] || src['manifest.yml'];
  if (contribRaw) {
    const doc = loadYaml(contribRaw, 'contribution.yaml');
    const declared = doc.kind || (Array.isArray(doc.kinds) && doc.kinds[0]);
    const kind = normalizeModuleKind(declared || 'cli');
    if (kind === 'sql') return { ...packageFromFiles(src), contribution: doc };
    return { kind, contribution: doc };
  }
  if (manifestRaw) {
    const manifest = loadYaml(manifestRaw, 'manifest.yaml');
    const looksSql = Boolean(manifest.sql || src['sql/compute.sql'] || manifest.kind === 'sql');
    if (looksSql) return packageFromFiles(src);
    return { kind: 'dataset', manifest };
  }
  throw Object.assign(
    new Error('A team module needs contribution.yaml, or manifest.yaml for a SQL job or sample dataset.'),
    { status: 400 }
  );
}

export function packageFromFiles(files) {
  const src = files && typeof files === 'object' ? files : {};
  const manifestRaw = src['manifest.yaml'] || src['manifest.yml'];
  if (!manifestRaw) {
    throw Object.assign(new Error('A SQL team module needs manifest.yaml.'), { status: 400 });
  }
  const manifest = loadYaml(manifestRaw, 'manifest.yaml');
  const sqlRel = String(manifest.sql || 'sql/compute.sql').replace(/^\/+/, '');
  if (!src[sqlRel]) {
    throw Object.assign(new Error(`${sqlRel} is missing. Add it or set sql: in the manifest.`), { status: 400 });
  }
  return { kind: 'sql', manifest, template: String(src[sqlRel]), sqlRel };
}

function publicRow(row, { includeFiles = false } = {}) {
  if (!row) return null;
  const files = row.files && typeof row.files === 'object' ? row.files : {};
  return {
    id: row.id,
    team_id: row.team_id,
    slug: row.slug,
    title: row.title,
    summary: row.summary,
    kind: row.kind || 'sql',
    kinds: [row.kind || 'sql'],
    language: languageForKind(row.kind || 'sql'),
    status: row.status,
    repo_url: row.repo_url || null,
    repo_tag: row.repo_tag || null,
    submit_note: row.submit_note || null,
    submitted_at: row.submitted_at || null,
    file_index: draftFileIndex(files),
    files: includeFiles ? publicFiles(files) : undefined,
    source_conversation_id: row.source_conversation_id,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

/**
 * A lab Admin is Admin of every team in their lab (ADR-036), so when listing as an Admin,
 * show every team module across the lab (not just teamId's own) — a module built for one
 * project's importer is then reusable from another team of the same lab without rebuilding it.
 * A non-admin (plain project User) only ever sees their own team's modules.
 */
export async function listTeamModules(teamId, { isAdmin = false } = {}) {
  if (isAdmin) {
    const res = await query(
      `SELECT m.id, m.team_id, m.slug, m.title, m.summary, m.kind, m.status, m.files, m.source_conversation_id,
              m.created_at, m.updated_at, m.repo_url, m.repo_tag, m.submit_note, m.submitted_at, t.name AS team_name
         FROM w4h.team_modules m
         JOIN w4h.teams t ON t.id = m.team_id
        WHERE t.lab_id = (SELECT lab_id FROM w4h.teams WHERE id = $1::uuid)
     ORDER BY m.updated_at DESC`,
      [teamId]
    );
    return res.rows.map((r) => ({ ...publicRow(r), team_name: r.team_name }));
  }
  const res = await query(
    `SELECT id, team_id, slug, title, summary, kind, status, files, source_conversation_id, created_at, updated_at,
            repo_url, repo_tag, submit_note, submitted_at
     FROM w4h.team_modules WHERE team_id = $1::uuid ORDER BY updated_at DESC`,
    [teamId]
  );
  return res.rows.map((r) => publicRow(r));
}

export async function getTeamModule(teamId, slug) {
  const res = await query(
    `SELECT * FROM w4h.team_modules WHERE team_id = $1::uuid AND slug = $2`,
    [teamId, slug]
  );
  return res.rowCount ? publicRow(res.rows[0], { includeFiles: true }) : null;
}

export async function getTeamModuleFiles(teamId, slug) {
  const res = await query(
    `SELECT files FROM w4h.team_modules WHERE team_id = $1::uuid AND slug = $2`,
    [teamId, slug]
  );
  if (!res.rowCount) return null;
  const files = res.rows[0].files && typeof res.rows[0].files === 'object' ? res.rows[0].files : {};
  return files;
}

export async function zipTeamModule(teamId, slug) {
  const files = await getTeamModuleFiles(teamId, slug);
  if (files == null) return null;
  if (!Object.keys(files).length) return Buffer.from([]);
  return zipDraftFiles(files);
}

async function conversationFiles(userId, conversationId) {
  const res = await query(
    `SELECT draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [conversationId, userId]
  );
  if (!res.rowCount) throw Object.assign(new Error('That chat was not found.'), { status: 404 });
  return assertFiles(res.rows[0].draft_files || {});
}

export async function upsertTeamModule(teamId, userId, body = {}) {
  const title = String(body.title || '').trim().slice(0, 120);
  if (!title) throw Object.assign(new Error('Give the module a title.'), { status: 400 });
  const slug = slugify(body.slug || title);
  const summary = String(body.summary || '').trim().slice(0, 400);
  let files = body.files && typeof body.files === 'object' ? assertFiles(body.files) : null;
  if (body.from_conversation_id) {
    files = await conversationFiles(userId, body.from_conversation_id);
  }
  if (!files || !Object.keys(files).length) {
    throw Object.assign(new Error('Save prototype files from chat, or send files.'), { status: 400 });
  }
  const inspected = inspectModuleFiles(files);
  const convId = body.from_conversation_id || null;
  const res = await query(
    `INSERT INTO w4h.team_modules
       (team_id, slug, title, summary, kind, files, source_conversation_id, created_by, updated_by)
     VALUES ($1::uuid, $2, $3, $4, $5, $6::jsonb, $7::uuid, $8, $8)
     ON CONFLICT (team_id, slug) DO UPDATE SET
       title = EXCLUDED.title,
       summary = EXCLUDED.summary,
       kind = EXCLUDED.kind,
       files = EXCLUDED.files,
       source_conversation_id = COALESCE(EXCLUDED.source_conversation_id, w4h.team_modules.source_conversation_id),
       updated_by = EXCLUDED.updated_by,
       updated_at = NOW(),
       status = CASE WHEN w4h.team_modules.status = 'submitted' THEN 'draft' ELSE w4h.team_modules.status END
     RETURNING *`,
    [teamId, slug, title, summary, inspected.kind, JSON.stringify(files), convId, userId]
  );
  return publicRow(res.rows[0], { includeFiles: true });
}

export async function updateTeamModule(teamId, slug, userId, patch = {}) {
  const current = await query(
    `SELECT * FROM w4h.team_modules WHERE team_id = $1::uuid AND slug = $2`,
    [teamId, slug]
  );
  if (!current.rowCount) return null;
  const row = current.rows[0];
  const sets = ['updated_at = NOW()', 'updated_by = $3'];
  const values = [teamId, slug, userId];
  let p = 4;
  if (patch.title != null) {
    const title = String(patch.title).trim().slice(0, 120);
    if (!title) throw Object.assign(new Error('Title cannot be empty.'), { status: 400 });
    sets.push(`title = $${p++}`);
    values.push(title);
  }
  if (patch.summary != null) {
    sets.push(`summary = $${p++}`);
    values.push(String(patch.summary).trim().slice(0, 400));
  }
  if (patch.status != null) {
    const status = String(patch.status).trim();
    if (!STATUSES.has(status)) throw Object.assign(new Error('Status is draft, ready or submitted.'), { status: 400 });
    sets.push(`status = $${p++}`);
    values.push(status);
  }
  if (patch.repo_url !== undefined) {
    const url = patch.repo_url ? normalizeRepoUrl(patch.repo_url) : null;
    sets.push(`repo_url = $${p++}`);
    values.push(url);
    // A different repository is a different submission.
    if (url !== (row.repo_url || null)) {
      sets.push(`status = CASE WHEN w4h.team_modules.status = 'submitted' THEN 'draft' ELSE w4h.team_modules.status END`);
    }
  }
  if (patch.repo_tag !== undefined) {
    sets.push(`repo_tag = $${p++}`);
    values.push(normalizeRepoTag(patch.repo_tag));
  }
  if (patch.files && typeof patch.files === 'object') {
    const files = assertFiles(patch.files);
    const inspected = inspectModuleFiles(files);
    sets.push(`files = $${p++}::jsonb`);
    values.push(JSON.stringify(files));
    sets.push(`kind = $${p++}`);
    values.push(inspected.kind);
    sets.push(`status = CASE WHEN w4h.team_modules.status = 'submitted' THEN 'draft' ELSE w4h.team_modules.status END`);
  }
  const res = await query(
    `UPDATE w4h.team_modules SET ${sets.join(', ')} WHERE team_id = $1::uuid AND slug = $2 RETURNING *`,
    values
  );
  return publicRow(res.rows[0] || row, { includeFiles: true });
}

export async function deleteTeamModule(teamId, slug) {
  const res = await query(
    `DELETE FROM w4h.team_modules WHERE team_id = $1::uuid AND slug = $2 RETURNING id`,
    [teamId, slug]
  );
  return res.rowCount > 0;
}

/** A public https git URL (GitHub, GitLab, …): https://host/owner/repo, no .git, no query. */
export function normalizeRepoUrl(raw) {
  let u;
  try {
    u = new URL(String(raw || '').trim());
  } catch {
    throw Object.assign(new Error('Paste the repository address, like https://github.com/your-lab/activpal-importer.'), { status: 400 });
  }
  const parts = u.pathname.split('/').filter(Boolean);
  if (parts[1]) parts[1] = parts[1].replace(/\.git$/, '');
  if (u.protocol !== 'https:' || parts.length < 2 || u.username || u.password) {
    throw Object.assign(new Error('Use the https address of the repository, like https://github.com/your-lab/activpal-importer.'), { status: 400 });
  }
  return `https://${u.host.toLowerCase()}/${parts.slice(0, 2).join('/')}`;
}

export function normalizeRepoTag(raw) {
  const t = String(raw || '').trim();
  if (!t) return null;
  if (!/^v\d+\.\d+\.\d+$/.test(t)) {
    throw Object.assign(new Error('A version tag looks like v0.1.0.'), { status: 400 });
  }
  return t;
}

/**
 * Is a GitHub repository public? true / false, or null when GitHub cannot be asked
 * (other hosts, network). Sends only the repository address.
 */
export async function isPublicRepo(url, fetchImpl = globalThis.fetch) {
  const m = /^https:\/\/github\.com\/([^/]+)\/([^/]+)$/.exec(url || '');
  if (!m || !fetchImpl) return null;
  try {
    const res = await fetchImpl(`https://api.github.com/repos/${m[1]}/${m[2]}`, {
      headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'w4h-api' },
      signal: AbortSignal.timeout(8000),
    });
    if (res.status === 404) return false;
    if (!res.ok) return null;
    const body = await res.json();
    return body.private === false;
  } catch {
    return null;
  }
}

/** Submit to the W4H community catalog: the Super admin sees it in Platform Admin → Contributions. */
export async function submitTeamModule(teamId, slug, userId, { note = '', checkPublic = isPublicRepo } = {}) {
  const current = await query(
    `SELECT repo_url FROM w4h.team_modules WHERE team_id = $1::uuid AND slug = $2`,
    [teamId, slug]
  );
  if (!current.rowCount) return null;
  const url = current.rows[0].repo_url;
  if (!url) throw Object.assign(new Error('Link the public repository first (step 2).'), { status: 400 });
  const isPublic = await checkPublic(url);
  if (isPublic === false) {
    throw Object.assign(new Error('W4H cannot see that repository. Make it public on GitHub, then submit again.'), { status: 400 });
  }
  const res = await query(
    `UPDATE w4h.team_modules
        SET status = 'submitted', submitted_at = NOW(), submitted_by = $3, submit_note = $4,
            updated_at = NOW(), updated_by = $3
      WHERE team_id = $1::uuid AND slug = $2 RETURNING *`,
    [teamId, slug, userId, String(note || '').trim().slice(0, 600) || null]
  );
  return { ...publicRow(res.rows[0], { includeFiles: true }), public_checked: isPublic === true };
}

/** Every team's submissions, newest first, for the Super admin. No files, no data. */
export async function listSubmittedModules() {
  const res = await query(
    `SELECT m.id, m.team_id, m.slug, m.title, m.summary, m.kind, m.status, m.files, m.source_conversation_id,
            m.created_at, m.updated_at, m.repo_url, m.repo_tag, m.submit_note, m.submitted_at,
            t.name AS team_name, u.email AS submitted_by_email,
            EXISTS (SELECT 1 FROM w4h.contributions c
                     WHERE regexp_replace(lower(c.repo_url), '(\\.git)?/*$', '') = lower(m.repo_url)) AS listed
       FROM w4h.team_modules m
       JOIN w4h.teams t ON t.id = m.team_id
  LEFT JOIN w4h.users u ON u.id = m.submitted_by
      WHERE m.status = 'submitted'
   ORDER BY m.submitted_at DESC NULLS LAST`
  );
  return res.rows.map((r) => ({
    ...publicRow(r),
    team_name: r.team_name,
    submitted_by_email: r.submitted_by_email || null,
    listed: !!r.listed,
  }));
}
