/**
 * Labs (ADR-036). A lab holds one or more teams and is run by its Admins.
 * `w4h.lab_members` is the source of truth for Admin. `team_members.role = 'team_admin'` is kept
 * as a copy on every team of the lab so every team-scoped check keeps working unchanged.
 */
import { query } from '../db.js';
import { isSuperAdmin } from './utils/user.js';

const LOGO_MIMES = new Set(['image/png', 'image/jpeg', 'image/webp']);
export const LOGO_MAX_BYTES = 256 * 1024;
export const WORDMARK_MAX = 24;

function slugify(input) {
  return String(input || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '');
}

async function uniqueLabSlug(run, base) {
  const root = slugify(base) || `lab-${Date.now()}`;
  let slug = root;
  for (let i = 1; ; i += 1) {
    const hit = await run(`SELECT 1 FROM w4h.labs WHERE slug = $1`, [slug]);
    if (!hit.rowCount) return slug;
    slug = `${root}-${i}`;
  }
}

/**
 * One lab per Admin: a PI's funding/compliance silos are teams within their lab, not a second
 * lab, and co-running someone else's group is a governance (IRB) question, not a thing this app
 * models. Throws `{ status, message }` if `userId` already Admins a different lab.
 */
async function assertNotAlreadyLabAdminElsewhere(run, userId, excludeLabId) {
  const existing = await run(
    excludeLabId
      ? `SELECT lab_id FROM w4h.lab_members WHERE user_id = $1 AND lab_id <> $2::uuid LIMIT 1`
      : `SELECT lab_id FROM w4h.lab_members WHERE user_id = $1 LIMIT 1`,
    excludeLabId ? [userId, excludeLabId] : [userId]
  );
  if (existing.rowCount) {
    const err = new Error('This account is already Admin of another lab. One lab per Admin.');
    err.status = 400;
    throw err;
  }
}

/** Create a lab with `userId` as its only Admin. `run` is `query` or a transaction's `query`. */
export async function insertLab(run, { name, userId }) {
  if (userId != null) {
    await assertNotAlreadyLabAdminElsewhere(run, userId, null);
  }
  const slug = await uniqueLabSlug(run, name);
  const res = await run(
    `INSERT INTO w4h.labs (slug, name) VALUES ($1, $2)
     RETURNING id, slug, name, wordmark, created_at, updated_at`,
    [slug, name]
  );
  const lab = res.rows[0];
  if (userId != null) {
    await run(
      `INSERT INTO w4h.lab_members (lab_id, user_id, role) VALUES ($1::uuid, $2, 'admin')
       ON CONFLICT (lab_id, user_id) DO NOTHING`,
      [lab.id, userId]
    );
  }
  return lab;
}

/**
 * Same backfill as data/schema.sql, for teams inserted directly (fixtures, scripts): a team with
 * no lab becomes its own lab, and its `team_admin` members become the lab's Admins.
 */
export async function ensureLabsForTeams(run) {
  await run(
    `INSERT INTO w4h.labs (id, slug, name)
     SELECT t.id,
            CASE WHEN EXISTS (SELECT 1 FROM w4h.labs l WHERE l.slug = t.slug)
                 THEN t.slug || '-' || left(t.id::text, 8) ELSE t.slug END,
            t.name
     FROM w4h.teams t WHERE t.lab_id IS NULL
     ON CONFLICT (id) DO NOTHING`
  );
  await run(
    `UPDATE w4h.teams t SET lab_id = t.id
     WHERE t.lab_id IS NULL AND EXISTS (SELECT 1 FROM w4h.labs l WHERE l.id = t.id)`
  );
  await run(
    `INSERT INTO w4h.lab_members (lab_id, user_id, role)
     SELECT DISTINCT t.lab_id, tm.user_id, 'admin'
     FROM w4h.team_members tm JOIN w4h.teams t ON t.id = tm.team_id
     WHERE tm.role = 'team_admin' AND t.lab_id IS NOT NULL
     ON CONFLICT (lab_id, user_id) DO NOTHING`
  );
  await mergeBackfillLabsSharingAdmins(run);
}

/**
 * Teams that share the same Admins are one lab (ADR-036). Only 1:1 backfill labs
 * (lab.id = a team id) are merged so an explicit New lab stays its own row.
 */
export async function mergeBackfillLabsSharingAdmins(run) {
  await run(`
    DO $merge$
    DECLARE
      rec RECORD;
    BEGIN
      FOR rec IN
        WITH backfill AS (
          SELECT l.id FROM w4h.labs l
          WHERE EXISTS (SELECT 1 FROM w4h.teams t WHERE t.id = l.id)
        ),
        admin_sets AS (
          SELECT lm.lab_id,
                 coalesce(string_agg(lm.user_id::text, ',' ORDER BY lm.user_id), '') AS admins
          FROM w4h.lab_members lm
          JOIN backfill b ON b.id = lm.lab_id
          GROUP BY lm.lab_id
        ),
        ranked AS (
          SELECT a.lab_id, a.admins,
                 row_number() OVER (
                   PARTITION BY a.admins
                   ORDER BY (br.lab_id IS NOT NULL) DESC, l.created_at ASC, l.id ASC
                 ) AS rn
          FROM admin_sets a
          JOIN w4h.labs l ON l.id = a.lab_id
          LEFT JOIN w4h.lab_branding br ON br.lab_id = l.id
          WHERE a.admins <> ''
        )
        SELECT r.lab_id AS drop_id, k.lab_id AS keep_id
        FROM ranked r
        JOIN ranked k ON k.admins = r.admins AND k.rn = 1
        WHERE r.rn > 1
      LOOP
        UPDATE w4h.teams SET lab_id = rec.keep_id, updated_at = CURRENT_TIMESTAMP
         WHERE lab_id = rec.drop_id;
        INSERT INTO w4h.lab_members (lab_id, user_id, role)
        SELECT rec.keep_id, user_id, role FROM w4h.lab_members WHERE lab_id = rec.drop_id
        ON CONFLICT (lab_id, user_id) DO NOTHING;
        INSERT INTO w4h.lab_branding (lab_id, logo, logo_mime, updated_at, updated_by)
        SELECT rec.keep_id, logo, logo_mime, updated_at, updated_by
        FROM w4h.lab_branding WHERE lab_id = rec.drop_id
        ON CONFLICT (lab_id) DO NOTHING;
        INSERT INTO w4h.lab_ai_settings (lab_id, enabled, anthropic_api_key_encrypted, anthropic_key_prefix,
                                         monthly_token_quota, updated_at, updated_by)
        SELECT rec.keep_id, enabled, anthropic_api_key_encrypted, anthropic_key_prefix,
               monthly_token_quota, updated_at, updated_by
        FROM w4h.lab_ai_settings WHERE lab_id = rec.drop_id
        ON CONFLICT (lab_id) DO NOTHING;
        DELETE FROM w4h.labs WHERE id = rec.drop_id;
      END LOOP;
    END
    $merge$
  `);
}

/** Every lab Admin is `team_admin` on every team of the lab; nobody else is. */
export async function syncLabAdmins(run, labId) {
  if (!labId) return;
  await run(
    `INSERT INTO w4h.team_members (team_id, user_id, role)
     SELECT t.id, lm.user_id, 'team_admin'
     FROM w4h.lab_members lm
     JOIN w4h.teams t ON t.lab_id = lm.lab_id
     WHERE lm.lab_id = $1::uuid
     ON CONFLICT (team_id, user_id) DO UPDATE SET role = 'team_admin'`,
    [labId]
  );
  await run(
    `UPDATE w4h.team_members tm SET role = 'member'
     FROM w4h.teams t
     WHERE t.id = tm.team_id AND t.lab_id = $1::uuid AND tm.role = 'team_admin'
       AND NOT EXISTS (
         SELECT 1 FROM w4h.lab_members lm WHERE lm.lab_id = $1::uuid AND lm.user_id = tm.user_id
       )`,
    [labId]
  );
}

export async function labIdForTeam(teamId, run = query) {
  if (!teamId) return null;
  const res = await run(`SELECT lab_id::text AS lab_id FROM w4h.teams WHERE id = $1::uuid`, [teamId]);
  return res.rows[0]?.lab_id || null;
}

export async function getLab(labId) {
  const res = await query(
    `SELECT l.id, l.slug, l.name, l.wordmark, l.status, l.created_at, l.updated_at,
            (b.lab_id IS NOT NULL) AS has_logo, b.updated_at AS logo_updated_at
     FROM w4h.labs l
     LEFT JOIN w4h.lab_branding b ON b.lab_id = l.id
     WHERE l.id = $1::uuid`,
    [labId]
  );
  return res.rows[0] || null;
}

export async function isLabAdmin(user, labId) {
  if (!user || user.id == null || !labId || isSuperAdmin(user.role)) return false;
  const res = await query(
    `SELECT 1 FROM w4h.lab_members WHERE lab_id = $1::uuid AND user_id = $2`,
    [labId, user.id]
  );
  return res.rowCount > 0;
}

/** On the lab: an Admin, or a member of any of its teams. */
export async function isOnLab(user, labId) {
  if (!user || user.id == null || !labId) return false;
  if (await isLabAdmin(user, labId)) return true;
  const res = await query(
    `SELECT 1 FROM w4h.team_members tm JOIN w4h.teams t ON t.id = tm.team_id
     WHERE t.lab_id = $1::uuid AND tm.user_id = $2 LIMIT 1`,
    [labId, user.id]
  );
  return res.rowCount > 0;
}

export async function adminLabIdsForUser(userId) {
  if (userId == null) return [];
  const res = await query(
    `SELECT lab_id::text AS lab_id FROM w4h.lab_members WHERE user_id = $1`,
    [userId]
  );
  return res.rows.map((r) => r.lab_id);
}

/** Labs the person belongs to, for the session: Admin labs plus labs of the teams they are on. */
export async function listLabsForUser(userId) {
  if (userId == null) return [];
  const res = await query(
    `WITH mine AS (
       SELECT lab_id FROM w4h.lab_members WHERE user_id = $1
       UNION
       SELECT t.lab_id FROM w4h.team_members tm JOIN w4h.teams t ON t.id = tm.team_id
       WHERE tm.user_id = $1 AND t.lab_id IS NOT NULL
     )
     SELECT l.id::text AS id, l.slug, l.name, l.wordmark,
            (b.lab_id IS NOT NULL) AS has_logo,
            b.updated_at AS logo_updated_at,
            EXISTS (SELECT 1 FROM w4h.lab_members lm WHERE lm.lab_id = l.id AND lm.user_id = $1) AS is_admin,
            COALESCE((SELECT json_agg(t.id::text ORDER BY t.name) FROM w4h.teams t
                      WHERE t.lab_id = l.id AND t.status = 'active'), '[]'::json) AS team_ids
     FROM w4h.labs l
     JOIN mine ON mine.lab_id = l.id
     LEFT JOIN w4h.lab_branding b ON b.lab_id = l.id
     WHERE l.status = 'active'
     ORDER BY l.name ASC`,
    [userId]
  );
  return res.rows.map((r) => ({
    id: r.id,
    slug: r.slug,
    name: r.name,
    wordmark: r.wordmark || null,
    has_logo: !!r.has_logo,
    logo_version: r.logo_updated_at ? new Date(r.logo_updated_at).getTime() : null,
    role: r.is_admin ? 'admin' : 'member',
    team_ids: Array.isArray(r.team_ids) ? r.team_ids : [],
  }));
}

/** Teams of any status belonging to the lab — the hard-delete precondition (ADR-036 §8). */
export async function countTeamsInLab(labId) {
  const res = await query(`SELECT COUNT(*)::int AS n FROM w4h.teams WHERE lab_id = $1::uuid`, [labId]);
  return res.rows[0]?.n || 0;
}

/**
 * Admins of `labId` who would be left with zero *other* active labs if `labId` stopped
 * counting (deactivated or deleted). Empty array means the action is safe.
 */
export async function labAdminsStrandedWithout(labId) {
  const res = await query(
    `SELECT u.id, u.name, u.email
     FROM w4h.lab_members lm
     JOIN w4h.users u ON u.id = lm.user_id
     WHERE lm.lab_id = $1::uuid
       AND NOT EXISTS (
         SELECT 1 FROM w4h.lab_members lm2
         JOIN w4h.labs l2 ON l2.id = lm2.lab_id
         WHERE lm2.user_id = lm.user_id AND lm2.lab_id <> $1::uuid AND l2.status = 'active'
       )
     ORDER BY u.name ASC NULLS LAST, u.email ASC`,
    [labId]
  );
  return res.rows;
}

/** Deactivate a lab and cascade-deactivate its currently-active teams (ADR-036 §8). Returns the ids deactivated. */
export async function deactivateLab(run, labId) {
  await run(
    `UPDATE w4h.labs SET status = 'deactivated', updated_at = now() WHERE id = $1::uuid`,
    [labId]
  );
  const teams = await run(
    `UPDATE w4h.teams SET status = 'deactivated', updated_at = CURRENT_TIMESTAMP
     WHERE lab_id = $1::uuid AND status = 'active'
     RETURNING id`,
    [labId]
  );
  return teams.rows.map((r) => r.id);
}

/** Reactivate a lab. Does not cascade-reactivate its teams (ADR-036 §8). */
export async function reactivateLab(run, labId) {
  await run(
    `UPDATE w4h.labs SET status = 'active', updated_at = now() WHERE id = $1::uuid`,
    [labId]
  );
}

/**
 * Hard-delete a lab (ADR-036 §8, amends ADR-010): the one entity in W4H this is allowed for,
 * and only while it has zero teams — `teams.lab_id ... ON DELETE RESTRICT` makes this structural,
 * not just an application check, so a team/project/dataset can never be reached by it.
 * Throws `{ status, message }` if the lab still has a team. Returns a snapshot for the audit log,
 * since the row (and its name) will not exist to read afterward.
 */
export async function deleteEmptyLab(run, labId) {
  const teamCount = await countTeamsInLab(labId);
  if (teamCount > 0) {
    const err = new Error('This lab still has a team. Move it to another lab, or deactivate the lab instead.');
    err.status = 409;
    throw err;
  }
  const lab = await run(`SELECT id, slug, name FROM w4h.labs WHERE id = $1::uuid`, [labId]);
  if (!lab.rowCount) return null;
  const admins = await run(
    `SELECT u.id, u.name, u.email FROM w4h.lab_members lm JOIN w4h.users u ON u.id = lm.user_id
     WHERE lm.lab_id = $1::uuid`,
    [labId]
  );
  await run(`DELETE FROM w4h.labs WHERE id = $1::uuid`, [labId]);
  return { ...lab.rows[0], admins: admins.rows };
}

export async function listLabTeams(labId) {
  const res = await query(
    `SELECT t.id, t.slug, t.name, t.status,
            (SELECT COUNT(*)::int FROM w4h.projects p WHERE p.team_id = t.id AND p.status = 'active') AS project_count,
            (SELECT COUNT(*)::int FROM w4h.datasets d WHERE d.team_id = t.id
               AND COALESCE(d.status, 'active') = 'active') AS dataset_count
     FROM w4h.teams t
     WHERE t.lab_id = $1::uuid
     ORDER BY t.name ASC`,
    [labId]
  );
  return res.rows;
}

export async function listLabAdmins(labId) {
  const res = await query(
    `SELECT u.id, u.name, u.email, u.status, lm.created_at
     FROM w4h.lab_members lm
     JOIN w4h.users u ON u.id = lm.user_id
     WHERE lm.lab_id = $1::uuid
     ORDER BY u.name ASC NULLS LAST, u.email ASC`,
    [labId]
  );
  return res.rows;
}

export async function addLabAdmin(run, labId, userId) {
  await assertNotAlreadyLabAdminElsewhere(run, userId, labId);
  await run(
    `INSERT INTO w4h.lab_members (lab_id, user_id, role) VALUES ($1::uuid, $2, 'admin')
     ON CONFLICT (lab_id, user_id) DO NOTHING`,
    [labId, userId]
  );
  await syncLabAdmins(run, labId);
}

/** Throws `{ status, message }` when the removal would leave the lab with no Admin. */
export async function removeLabAdmin(run, labId, userId) {
  const count = await run(
    `SELECT COUNT(*)::int AS n FROM w4h.lab_members WHERE lab_id = $1::uuid`,
    [labId]
  );
  const on = await run(
    `SELECT 1 FROM w4h.lab_members WHERE lab_id = $1::uuid AND user_id = $2`,
    [labId, userId]
  );
  if (!on.rowCount) return false;
  if ((count.rows[0]?.n || 0) <= 1) {
    const err = new Error('A lab must keep at least one Admin. Make someone else an Admin first.');
    err.status = 400;
    throw err;
  }
  await run(`DELETE FROM w4h.lab_members WHERE lab_id = $1::uuid AND user_id = $2`, [labId, userId]);
  await syncLabAdmins(run, labId);
  return true;
}

/** Move a team (with its datasets, projects and people) to another lab. */
export async function moveTeamToLab(run, teamId, toLabId) {
  const fromLabId = await labIdForTeam(teamId, run);
  await run(
    `UPDATE w4h.teams SET lab_id = $2::uuid, updated_at = CURRENT_TIMESTAMP WHERE id = $1::uuid`,
    [teamId, toLabId]
  );
  // Admins of the old lab keep no Admin on this team unless they also run the new lab.
  await syncLabAdmins(run, toLabId);
  return fromLabId;
}

/**
 * After a team-scoped role change (users edit screen, team roster), carry it to the lab:
 * `team_admin` anywhere in a lab makes them its Admin; no `team_admin` left in a lab where they
 * were Admin removes them (unless they are its last Admin).
 */
export async function reconcileLabAdminsForUser(run, userId) {
  const rows = await run(
    `SELECT t.lab_id::text AS lab_id,
            bool_or(tm.role = 'team_admin') AS any_admin,
            EXISTS (SELECT 1 FROM w4h.lab_members lm WHERE lm.lab_id = t.lab_id AND lm.user_id = $1) AS is_lab_admin
     FROM w4h.team_members tm
     JOIN w4h.teams t ON t.id = tm.team_id
     WHERE tm.user_id = $1 AND t.lab_id IS NOT NULL
     GROUP BY t.lab_id`,
    [userId]
  );
  for (const r of rows.rows) {
    if (r.any_admin && !r.is_lab_admin) {
      await addLabAdmin(run, r.lab_id, userId);
    } else if (r.any_admin && r.is_lab_admin) {
      await syncLabAdmins(run, r.lab_id);
    } else if (!r.any_admin && r.is_lab_admin) {
      try {
        await removeLabAdmin(run, r.lab_id, userId);
      } catch {
        await syncLabAdmins(run, r.lab_id);
      }
    }
  }
}

export function parseLogoDataUrl(dataUrl) {
  const m = /^data:(image\/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=\s]+)$/.exec(String(dataUrl || ''));
  if (!m || !LOGO_MIMES.has(m[1])) {
    const err = new Error('Logo must be a PNG, JPEG or WebP image.');
    err.status = 400;
    throw err;
  }
  const bytes = Buffer.from(m[2], 'base64');
  if (!bytes.length || bytes.length > LOGO_MAX_BYTES) {
    const err = new Error(`Logo must be at most ${Math.round(LOGO_MAX_BYTES / 1024)} KB.`);
    err.status = 400;
    throw err;
  }
  if (!logoBytesMatch(m[1], bytes)) {
    const err = new Error('The file content does not match its image type.');
    err.status = 400;
    throw err;
  }
  return { mime: m[1], bytes };
}

function logoBytesMatch(mime, b) {
  if (mime === 'image/png') return b.length > 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;
  if (mime === 'image/jpeg') return b.length > 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
  if (mime === 'image/webp') {
    return b.length > 12 && b.toString('ascii', 0, 4) === 'RIFF' && b.toString('ascii', 8, 12) === 'WEBP';
  }
  return false;
}

export async function setLabLogo(labId, { mime, bytes }, userId) {
  await query(
    `INSERT INTO w4h.lab_branding (lab_id, logo, logo_mime, updated_at, updated_by)
     VALUES ($1::uuid, $2, $3, now(), $4)
     ON CONFLICT (lab_id) DO UPDATE SET logo = EXCLUDED.logo, logo_mime = EXCLUDED.logo_mime,
       updated_at = now(), updated_by = EXCLUDED.updated_by`,
    [labId, bytes, mime, userId || null]
  );
}

export async function clearLabLogo(labId) {
  await query(`DELETE FROM w4h.lab_branding WHERE lab_id = $1::uuid`, [labId]);
}

export async function getLabLogo(labId) {
  const res = await query(
    `SELECT logo, logo_mime, updated_at FROM w4h.lab_branding WHERE lab_id = $1::uuid`,
    [labId]
  );
  return res.rows[0] || null;
}
