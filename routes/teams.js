import express from 'express';
import { authenticate, requireTeamAdmin, requirePlatformAdmin } from '../auth.js';
import { query } from '../db.js';
import {
  isSuperAdmin,
  canManageTeamAsync,
  canCreateTeamsAsync,
  isTeamAdminOnTeam,
  normalizeTeamMemberRole,
  TEAM_MEMBER_ROLES,
} from '../lib/utils/user.js';
import {
  insertLab,
  syncLabAdmins,
  labIdForTeam,
  adminLabIdsForUser,
  isLabAdmin,
  addLabAdmin,
  removeLabAdmin,
  moveTeamToLab,
} from '../lib/labs.js';
import { writeAuditLogSafe } from '../lib/utils/audit.js';
import { isMailerConfigured, sendMail } from '../lib/mailer.js';
import { appBaseUrl } from '../lib/invitations.js';
import { escapeHtml } from '../lib/access-requests.js';

const router = express.Router();
const SCHEMA = 'w4h';

router.get('/', authenticate, requireTeamAdmin, listTeams);
router.post('/', authenticate, createTeam);
router.get('/:id', authenticate, getTeam);
router.patch('/:id', authenticate, requireTeamAdmin, updateTeam);
router.post('/:id/move', authenticate, requireTeamAdmin, moveTeam);
router.delete('/:id', authenticate, requireTeamAdmin, deleteTeam);
router.post('/:id/members', authenticate, requireTeamAdmin, addTeamMember);
router.patch('/:id/members/:userId', authenticate, requireTeamAdmin, updateTeamMember);
router.delete('/:id/members/:userId', authenticate, requireTeamAdmin, removeTeamMember);

async function assertCanAccessTeam(req, teamId) {
  return isTeamAdminOnTeam(req.user.id, teamId, req.user.role);
}

async function actorIsScopedTeamAdmin(user) {
  if (isSuperAdmin(user.role)) return false;
  return canManageTeamAsync(user);
}

async function listTeamMembers(teamId) {
  const members = await query(
    `SELECT u.id, u.name, u.email, u.role AS platform_role, u.status,
            tm.role AS team_role,
            EXISTS (
              SELECT 1 FROM ${SCHEMA}.lab_members lm
              JOIN ${SCHEMA}.teams t ON t.lab_id = lm.lab_id
              WHERE t.id = tm.team_id AND lm.user_id = u.id
            ) AS is_lab_admin
     FROM ${SCHEMA}.team_members tm
     JOIN ${SCHEMA}.users u ON u.id = tm.user_id
     WHERE tm.team_id = $1::uuid
     ORDER BY u.name ASC`,
    [teamId]
  );
  return members.rows.map((m) => ({
    id: m.id,
    name: m.name,
    email: m.email,
    status: m.status,
    role: m.platform_role,
    platform_role: m.platform_role,
    team_role: m.team_role || TEAM_MEMBER_ROLES.MEMBER,
    is_lab_admin: !!m.is_lab_admin,
  }));
}

function slugify(input) {
  return String(input || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '');
}

async function ensureUniqueSlug(base) {
  const baseSlug = slugify(base) || `team-${Date.now()}`;
  let slug = baseSlug;
  let i = 1;
  while (true) {
    const check = await query(`SELECT id FROM ${SCHEMA}.teams WHERE slug = $1`, [slug]);
    if (!check.rowCount) return slug;
    slug = `${baseSlug}-${i}`;
    i += 1;
  }
}

/**
 * Create a team in `labId`; with no `labId`, first create a lab (named `labName`, else the team's
 * name) with `userId` as its Admin (ADR-036). The lab's Admins become the team's Admins.
 * `run` is `query` or a transaction client's bound `query` (built-in bootstrap, ADR-031 §4).
 */
export async function insertTeamWithAdmin(run, { name, slug, userId, labId = null, labName = null }) {
  let lab = labId;
  if (!lab) {
    lab = (await insertLab(run, { name: labName || name, userId })).id;
  }
  const uniqueSlug = await ensureUniqueSlug(slug || name);
  const result = await run(
    `INSERT INTO ${SCHEMA}.teams (slug, name, lab_id)
     VALUES ($1, $2, $3::uuid)
     RETURNING id, slug, name, status, lab_id, created_at, updated_at`,
    [uniqueSlug, name, lab]
  );
  const team = result.rows[0];
  await syncLabAdmins(run, lab);
  return team;
}

async function listTeams(req, res) {
  if (!(await canManageTeamAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    let sql = `
      SELECT
        t.id,
        t.slug,
        t.name,
        t.status,
        t.created_at,
        t.updated_at,
        t.lab_id,
        l.name AS lab_name,
        COUNT(DISTINCT tm.user_id)::int AS member_count,
        (SELECT COUNT(*)::int FROM ${SCHEMA}.projects p
          WHERE p.team_id = t.id AND p.status = 'active') AS project_count
      FROM ${SCHEMA}.teams t
      LEFT JOIN ${SCHEMA}.labs l ON l.id = t.lab_id
      LEFT JOIN ${SCHEMA}.team_members tm ON tm.team_id = t.id
    `;
    const params = [];

    if (await actorIsScopedTeamAdmin(req.user)) {
      sql += `
        JOIN ${SCHEMA}.team_members mine
          ON mine.team_id = t.id AND mine.user_id = $1
      `;
      params.push(req.user.id);
    }

    sql += `
      GROUP BY t.id, l.name
      ORDER BY l.name ASC NULLS LAST, t.name ASC
    `;

    const result = await query(sql, params);
    res.json(result.rows);
  } catch (error) {
    console.error('listTeams:', error);
    res.status(500).json({ error: error.message });
  }
}

async function createTeam(req, res) {
  // Super admins do not create teams: they approve access requests and the approved Admin
  // defines their own teams (ADR-028, T-15).
  if (isSuperAdmin(req.user?.role)) {
    return res.status(403).json({
      error: 'Super admins do not create teams. Approve an access request; the Admin creates their own team.',
    });
  }
  if (!(await canCreateTeamsAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    const name = String(req.body?.name || '').trim();
    if (!name) {
      return res.status(400).json({ error: 'name is required' });
    }
    // A new team goes in a lab the caller runs (ADR-036). With none yet (first sign-in), the
    // lab is created with it; with several, the caller says which.
    const myLabs = await adminLabIdsForUser(req.user.id);
    let labId = req.body?.lab_id ? String(req.body.lab_id) : null;
    if (labId && !myLabs.includes(labId)) {
      return res.status(403).json({ error: 'You are not an Admin of that lab' });
    }
    if (!labId && myLabs.length === 1) labId = myLabs[0];
    if (!labId && myLabs.length > 1) {
      return res.status(400).json({ error: 'lab_id is required: you run more than one lab' });
    }
    const labName = String(req.body?.lab_name || '').trim() || null;
    const team = await insertTeamWithAdmin(query, {
      name,
      slug: req.body?.slug,
      userId: req.user?.id,
      labId,
      labName,
    });
    if (!labId) {
      await writeAuditLogSafe(req, {
        action: 'lab.create',
        resourceType: 'lab',
        resourceId: team.lab_id,
        details: { name: labName || name, first_team_id: team.id },
      });
    }

    res.status(201).json(team);
  } catch (error) {
    if (error.code === '23505') {
      return res.status(409).json({ error: 'Team slug already exists' });
    }
    console.error('createTeam:', error);
    res.status(500).json({ error: error.message });
  }
}

async function userIsOnTeam(userId, teamId) {
  if (userId == null || !teamId) return false;
  const res = await query(
    `SELECT 1 FROM ${SCHEMA}.team_members WHERE team_id = $1::uuid AND user_id = $2`,
    [teamId, userId]
  );
  return res.rowCount > 0;
}

async function getTeam(req, res) {
  try {
    const teamId = req.params.id;
    if (isSuperAdmin(req.user.role)) {
      return res.status(403).json({ error: 'Super admin does not manage team membership' });
    }
    if (!(await userIsOnTeam(req.user.id, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }

    const team = await query(
      `SELECT t.id, t.slug, t.name, t.status, t.lab_id, l.name AS lab_name, t.created_at, t.updated_at
       FROM ${SCHEMA}.teams t LEFT JOIN ${SCHEMA}.labs l ON l.id = t.lab_id
       WHERE t.id = $1::uuid`,
      [teamId]
    );
    if (!team.rowCount) {
      return res.status(404).json({ error: 'Team not found' });
    }

    const members = await listTeamMembers(teamId);
    res.json({ ...team.rows[0], members });
  } catch (error) {
    console.error('getTeam:', error);
    res.status(500).json({ error: error.message });
  }
}

async function addTeamMember(req, res) {
  if (!(await canManageTeamAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    const teamId = req.params.id;
    if (!(await assertCanAccessTeam(req, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }

    const team = await query(`SELECT id, name FROM ${SCHEMA}.teams WHERE id = $1::uuid`, [teamId]);
    if (!team.rowCount) {
      return res.status(404).json({ error: 'Team not found' });
    }

    const userIdRaw = req.body?.user_id;
    const emailRaw = req.body?.email != null ? String(req.body.email).trim().toLowerCase() : '';
    const teamRole = normalizeTeamMemberRole(req.body?.role || TEAM_MEMBER_ROLES.MEMBER);

    // Scoped team admins cannot grant team_admin on a team unless they are team_admin there
    // (assertCanAccessTeam already requires that for non-super). Super admin can grant either.
    if (teamRole === TEAM_MEMBER_ROLES.TEAM_ADMIN
      && !isSuperAdmin(req.user.role)
      && !(await isTeamAdminOnTeam(req.user.id, teamId, req.user.role))) {
      return res.status(403).json({ error: 'Only a Team admin on this team can assign Team admin' });
    }

    let target;
    if (userIdRaw != null && userIdRaw !== '') {
      const found = await query(
        `SELECT id, name, email, role, status FROM ${SCHEMA}.users WHERE id = $1`,
        [Number(userIdRaw)]
      );
      target = found.rows[0];
    } else if (emailRaw) {
      const found = await query(
        `SELECT id, name, email, role, status FROM ${SCHEMA}.users WHERE lower(email) = $1`,
        [emailRaw]
      );
      target = found.rows[0];
    } else {
      return res.status(400).json({ error: 'user_id or email is required' });
    }

    if (!target) {
      return res.status(404).json({ error: 'User not found' });
    }
    if (target.status === 'discontinued') {
      return res.status(400).json({ error: 'Cannot add a discontinued user' });
    }
    if (isSuperAdmin(target.role)) {
      return res.status(400).json({
        error: 'Super admins are not added as team members for role management; they already have platform-wide access'
      });
    }

    // Team admins may only attach users they already manage (shared team membership),
    // unless Super admin.
    if (await actorIsScopedTeamAdmin(req.user)) {
      const overlap = await query(
        `SELECT 1
         FROM ${SCHEMA}.team_members mine
         JOIN ${SCHEMA}.team_members theirs
           ON theirs.team_id = mine.team_id AND theirs.user_id = $2
         WHERE mine.user_id = $1
         LIMIT 1`,
        [req.user.id, target.id]
      );
      if (!overlap.rowCount && Number(target.id) !== Number(req.user.id)) {
        return res.status(403).json({
          error: 'Can only add users who already belong to one of your teams'
        });
      }
    }

    const inserted = await query(
      `INSERT INTO ${SCHEMA}.team_members (team_id, user_id, role)
       VALUES ($1::uuid, $2, $3)
       ON CONFLICT (team_id, user_id) DO NOTHING
       RETURNING team_id, user_id, role`,
      [teamId, target.id, TEAM_MEMBER_ROLES.MEMBER]
    );

    if (!inserted.rowCount) {
      return res.status(409).json({ error: 'User is already a member of this team' });
    }
    // Admin is a lab role (ADR-036): Admin here means Admin of every team in the lab.
    if (teamRole === TEAM_MEMBER_ROLES.TEAM_ADMIN) {
      const labId = await labIdForTeam(teamId);
      await addLabAdmin(query, labId, target.id);
      await writeAuditLogSafe(req, {
        action: 'lab.admin.add', resourceType: 'lab', resourceId: labId, details: { user_id: target.id },
      });
    }

    // Existing account, not a new invite — let them know they now have access, same as an
    // invite email would, but worded for someone who can already sign in.
    if (isMailerConfigured() && target.email) {
      const teamName = team.rows[0].name || 'a team';
      const link = appBaseUrl();
      sendMail({
        to: target.email,
        subject: `You've been added to ${teamName} on W4H`,
        text:
          `Hello ${target.name || target.email},\n\n` +
          `You have been added to the ${teamName} team on W4H.\n\n` +
          (link ? `Sign in to see it: ${link}\n\n` : '') +
          `If you did not expect this, contact your team admin.\n`,
        html:
          `<p>Hello ${escapeHtml(target.name || target.email)},</p>` +
          `<p>You have been added to the <strong>${escapeHtml(teamName)}</strong> team on W4H.</p>` +
          (link ? `<p><a href="${link}">Sign in to see it</a></p>` : '') +
          `<p>If you did not expect this, contact your team admin.</p>`,
      }).catch((err) => console.error('addTeamMember notification email failed:', err));
    }

    const members = await listTeamMembers(teamId);
    res.status(201).json({
      success: true,
      message: 'Member added',
      member: members.find((m) => Number(m.id) === Number(target.id)),
      members
    });
  } catch (error) {
    if (error.status) return res.status(error.status).json({ error: error.message });
    console.error('addTeamMember:', error);
    res.status(500).json({ error: error.message });
  }
}

async function updateTeamMember(req, res) {
  if (!(await canManageTeamAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    const teamId = req.params.id;
    const userId = Number(req.params.userId);
    if (!(await assertCanAccessTeam(req, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }
    if (!Number.isFinite(userId)) {
      return res.status(400).json({ error: 'Invalid user id' });
    }

    const teamRole = normalizeTeamMemberRole(req.body?.role);
    if (req.body?.role == null) {
      return res.status(400).json({ error: 'role is required' });
    }

    const on = await query(
      `SELECT 1 FROM ${SCHEMA}.team_members WHERE team_id = $1::uuid AND user_id = $2`,
      [teamId, userId]
    );
    if (!on.rowCount) {
      return res.status(404).json({ error: 'Member not found on this team' });
    }
    // Admin is a lab role (ADR-036): promoting or demoting here applies to the whole lab.
    const labId = await labIdForTeam(teamId);
    if (teamRole === TEAM_MEMBER_ROLES.TEAM_ADMIN) {
      await addLabAdmin(query, labId, userId);
      await writeAuditLogSafe(req, {
        action: 'lab.admin.add', resourceType: 'lab', resourceId: labId, details: { user_id: userId },
      });
    } else {
      try {
        if (await removeLabAdmin(query, labId, userId)) {
          await writeAuditLogSafe(req, {
            action: 'lab.admin.remove', resourceType: 'lab', resourceId: labId, details: { user_id: userId },
          });
        }
      } catch (e) {
        return res.status(e.status || 500).json({ error: e.message });
      }
    }

    const members = await listTeamMembers(teamId);
    res.json({ success: true, message: 'Member role updated', members });
  } catch (error) {
    if (error.status) return res.status(error.status).json({ error: error.message });
    console.error('updateTeamMember:', error);
    res.status(500).json({ error: error.message });
  }
}

async function removeTeamMember(req, res) {
  if (!(await canManageTeamAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    const teamId = req.params.id;
    const userId = Number(req.params.userId);
    if (!(await assertCanAccessTeam(req, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }
    if (!Number.isFinite(userId)) {
      return res.status(400).json({ error: 'Invalid user id' });
    }

    const current = await query(
      `SELECT tm.role,
              (SELECT COUNT(*)::int FROM ${SCHEMA}.team_members x
                WHERE x.team_id = tm.team_id AND x.role = 'team_admin') AS admin_count
       FROM ${SCHEMA}.team_members tm
       WHERE tm.team_id = $1::uuid AND tm.user_id = $2`,
      [teamId, userId]
    );
    if (!current.rowCount) {
      return res.status(404).json({ error: 'Member not found on this team' });
    }
    // Removing someone's last team is allowed: their account stays active, just with no team,
    // lab or project until an Admin adds them to one again. Account-level cleanup (login/API
    // access) is a separate action — discontinue — not implied by losing a team seat.
    if (await isLabAdmin({ id: userId, role: null }, await labIdForTeam(teamId))) {
      return res.status(400).json({
        error: 'They are an Admin of this lab, so they are on every team in it. Remove them as Admin in Lab settings first.',
      });
    }
    if (current.rows[0].role === TEAM_MEMBER_ROLES.TEAM_ADMIN && current.rows[0].admin_count <= 1) {
      return res.status(400).json({ error: 'A team must keep at least one Admin. Make someone else an Admin first.' });
    }

    await query(
      `DELETE FROM ${SCHEMA}.team_members WHERE team_id = $1::uuid AND user_id = $2`,
      [teamId, userId]
    );

    // Project access follows team membership (P-12): drop their seats on this team's projects
    // unless they still belong to one of those projects' collaborating teams (ADR-027).
    await query(
      `DELETE FROM ${SCHEMA}.project_members pm
       USING ${SCHEMA}.projects p
       WHERE pm.project_id = p.id AND p.team_id = $1::uuid AND pm.user_id = $2
         AND NOT EXISTS (
           SELECT 1 FROM ${SCHEMA}.project_teams pt
           JOIN ${SCHEMA}.team_members tm ON tm.team_id = pt.team_id AND tm.user_id = pm.user_id
           WHERE pt.project_id = p.id AND pt.status = 'active'
         )`,
      [teamId, userId]
    );

    const members = await listTeamMembers(teamId);
    res.json({ success: true, message: 'Member removed', members });
  } catch (error) {
    console.error('removeTeamMember:', error);
    res.status(500).json({ error: error.message });
  }
}

/** POST /teams/:id/move { lab_id } — Admin of both labs; datasets, projects and people move with it. */
async function moveTeam(req, res) {
  try {
    const teamId = req.params.id;
    const toLabId = String(req.body?.lab_id || '');
    if (!toLabId) return res.status(400).json({ error: 'lab_id is required' });
    const fromLabId = await labIdForTeam(teamId);
    if (!fromLabId) return res.status(404).json({ error: 'Team not found' });
    if (fromLabId === toLabId) return res.status(400).json({ error: 'The team is already in that lab' });
    if (!(await isLabAdmin(req.user, fromLabId)) || !(await isLabAdmin(req.user, toLabId))) {
      return res.status(403).json({ error: 'You must be an Admin of both labs to move a team' });
    }
    const left = await query(
      `SELECT COUNT(*)::int AS n FROM ${SCHEMA}.teams WHERE lab_id = $1::uuid`,
      [fromLabId]
    );
    if ((left.rows[0]?.n || 0) <= 1) {
      return res.status(400).json({ error: 'This is the last team in its lab. A lab keeps at least one team.' });
    }
    await moveTeamToLab(query, teamId, toLabId);
    await writeAuditLogSafe(req, {
      action: 'team.move_lab',
      resourceType: 'team',
      resourceId: teamId,
      details: { from_lab_id: fromLabId, to_lab_id: toLabId },
    });
    res.json({ success: true, team_id: teamId, lab_id: toLabId });
  } catch (error) {
    console.error('moveTeam:', error);
    res.status(500).json({ error: error.message });
  }
}

/**
 * DELETE /teams/:id — hard delete, only once the team has no project and no dataset left (same
 * "empty first" shape as the lab hard-delete, ADR-036 §8, one level down). A team that still owns
 * either is not scaffolding — delete or move those first. `team_members` cascades; nothing else
 * does (PHI-bearing rows are never reachable from this: `projects.team_id` is `ON DELETE RESTRICT`
 * and would refuse the delete outright if the checks below were skipped).
 */
async function deleteTeam(req, res) {
  try {
    const teamId = req.params.id;
    const labId = await labIdForTeam(teamId);
    if (!labId) return res.status(404).json({ error: 'Team not found' });
    if (!isSuperAdmin(req.user.role) && !(await isLabAdmin(req.user, labId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }
    const name = await query(`SELECT name FROM ${SCHEMA}.teams WHERE id = $1::uuid`, [teamId]);
    if (!name.rowCount) return res.status(404).json({ error: 'Team not found' });

    const projectCount = await query(`SELECT COUNT(*)::int AS n FROM ${SCHEMA}.projects WHERE team_id = $1::uuid`, [teamId]);
    if (projectCount.rows[0].n > 0) {
      return res.status(409).json({
        error: `This team still owns ${projectCount.rows[0].n} ${projectCount.rows[0].n === 1 ? 'project' : 'projects'}. Delete or move them first.`,
      });
    }
    const datasetCount = await query(`SELECT COUNT(*)::int AS n FROM ${SCHEMA}.datasets WHERE team_id = $1::uuid`, [teamId]);
    if (datasetCount.rows[0].n > 0) {
      return res.status(409).json({
        error: `This team still owns ${datasetCount.rows[0].n} ${datasetCount.rows[0].n === 1 ? 'dataset' : 'datasets'}. Delete or reassign them first.`,
      });
    }

    const confirmName = String(req.body?.confirm_name || '').trim();
    if (req.body?.confirm !== true || confirmName !== (name.rows[0].name || '').trim()) {
      return res.status(400).json({
        error: 'Send confirm: true and confirm_name matching the team name exactly to delete it.',
      });
    }

    await writeAuditLogSafe(req, {
      action: 'team.delete',
      resourceType: 'team',
      resourceId: teamId,
      details: { name: name.rows[0].name, lab_id: labId },
    });
    await query(`DELETE FROM ${SCHEMA}.teams WHERE id = $1::uuid`, [teamId]);
    res.status(204).end();
  } catch (error) {
    console.error('deleteTeam:', error);
    res.status(500).json({ error: error.message });
  }
}

async function updateTeam(req, res) {
  if (!(await canManageTeamAsync(req.user))) {
    return res.status(403).json({ error: 'Unauthorized' });
  }
  try {
    const teamId = req.params.id;
    if (!(await assertCanAccessTeam(req, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }

    const name = req.body?.name != null ? String(req.body.name).trim() : null;
    const status = req.body?.status != null ? String(req.body.status).trim() : null;

    if (status && !isSuperAdmin(req.user.role)) {
      return res.status(403).json({ error: 'Only Super admins can change team status' });
    }

    const fields = [];
    const params = [];
    if (name) {
      params.push(name);
      fields.push(`name = $${params.length}`);
    }
    if (status) {
      params.push(status);
      fields.push(`status = $${params.length}`);
    }
    if (!fields.length) {
      return res.status(400).json({ error: 'No updates provided' });
    }
    fields.push('updated_at = CURRENT_TIMESTAMP');
    params.push(teamId);

    const result = await query(
      `UPDATE ${SCHEMA}.teams
       SET ${fields.join(', ')}
       WHERE id = $${params.length}::uuid
       RETURNING id, slug, name, status, created_at, updated_at`,
      params
    );
    if (!result.rowCount) {
      return res.status(404).json({ error: 'Team not found' });
    }
    res.json(result.rows[0]);
  } catch (error) {
    console.error('updateTeam:', error);
    res.status(500).json({ error: error.message });
  }
}

export default router;
