/**
 * Project access checks shared by the routes and the AI agent's tools (ADR-034), so both
 * apply exactly the same rules. Moved unchanged from routes/projects.js.
 */
import { query } from '../db.js';
import { isSuperAdmin } from './utils/user.js';

export async function getProjectTeamId(projectId) {
  const res = await query(`SELECT team_id FROM w4h.projects WHERE id = $1::uuid`, [projectId]);
  return res.rowCount ? res.rows[0].team_id : null;
}

export async function getMembership(projectId, userId) {
  const res = await query(
    `SELECT role
     FROM w4h.project_members
     WHERE project_id = $1::uuid AND user_id = $2`,
    [projectId, userId]
  );
  return res.rowCount ? res.rows[0] : null;
}

/** Project participant: project member, or team Admin on the owning team (not Super admin). */
export async function canReadProject(projectId, user) {
  if (!user) return false;
  if (isSuperAdmin(user.role)) return false;
  const member = await getMembership(projectId, user.id);
  if (member) return true;
  const teamId = await getProjectTeamId(projectId);
  if (!teamId) return false;
  // Per-team membership role only (ADR-004) — a global users.role = team_admin must not leak across teams.
  const teamRole = await query(
    `SELECT role FROM w4h.team_members WHERE team_id = $1::uuid AND user_id = $2`,
    [teamId, user.id]
  );
  return teamRole.rowCount > 0 && teamRole.rows[0].role === 'team_admin';
}

export async function canManageProject(projectId, user) {
  if (!user) return false;
  const teamId = await getProjectTeamId(projectId);
  if (teamId) {
    const teamRole = await query(
      `SELECT role FROM w4h.team_members WHERE team_id = $1::uuid AND user_id = $2`,
      [teamId, user.id]
    );
    if (teamRole.rowCount && teamRole.rows[0].role === 'team_admin') return true;
  }
  const member = await getMembership(projectId, user.id);
  return !!member && member.role === 'owner';
}

export async function resolveProjectId(projectRef) {
  const ref = String(projectRef || '').trim();
  if (!ref) return null;
  const found = await query(
    `SELECT id
     FROM w4h.projects
     WHERE id::text = $1 OR slug = $1
     LIMIT 1`,
    [ref]
  );
  return found.rowCount ? found.rows[0].id : null;
}
